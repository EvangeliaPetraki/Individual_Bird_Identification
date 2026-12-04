import csv
import math
import random
from collections import Counter
from pathlib import Path
# import sys
import numpy as np
import torch
import pandas as pd
from torch.utils.data import Dataset
from opensoundscape.sample import AudioSample

import soundfile as sf

# PROJECT_ROOT = Path(__file__).resolve().parent.parent
# sys.path.insert(0, str(PROJECT_ROOT))

from pipeline_config import(
    PROJECT_DIR,
    VOCALIZATION,
    DATASET_DIR,
    INDIVIDUAL_PREFIX,
    ANNOTATION_COLUMN,
)

SEED = 42
TRAIN_FRACTION = 0.6
VALIDATION_FRACTION = 0.2

OUTPUT_DIR = PROJECT_DIR / "Data" / "Splits" / VOCALIZATION

def find_named_file(directory: Path, stem: str, suffix: str) -> Path:
    # Search nested folders; stem excludes the extension and casefold ignores case.
    # Currently, suffix appears in the error message but does not filter matches.
    matches = [
        path
        for path in directory.rglob("*")
        if path.is_file()
        and path.stem.casefold() == stem.casefold()
    ]

    # Reject missing or ambiguous matches instead of choosing an arbitrary file.
    if len(matches) !=1: 
        raise ValueError(
            f"Expected one {stem}{suffix} in {directory}; found {len(matches)}."
        )

    return matches[0]

def read_metadata():
    path = PROJECT_DIR / "Data" / "Metadata.csv"
    metadata = {}

    # utf-8-sig removes an optional BOM so the first header is read as ID.
    # newline='' lets the CSV reader handle line endings itself.
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        # Each row becomes a dictionary keyed by the semicolon-separated headers.
        reader = csv.DictReader(file, delimiter=";")
        required = {"ID", "Population", "Date", "Recorder"}

        # Extra columns are allowed; an empty file is treated as having no headers.
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing metadata columns: {required}")

        for row in reader:
            individual_id = row["ID"].strip()

            # Keep only call or song IDs, according to pipeline_config.
            if not individual_id.startswith(INDIVIDUAL_PREFIX):
                continue

            # A repeated ID would silently replace its earlier row in the lookup.
            if individual_id in metadata:
                raise ValueError(f"Duplicate metadata ID: {individual_id}")

            # Index the full metadata row by ID for later annotation-to-metadata joins.
            metadata[individual_id] = row
    
    return metadata

def collect_examples():
    # Build an ID-to-metadata lookup so each annotated sound can be linked to its bird's population, recording date, and recorder.

    metadata = read_metadata()

    # Each entry will describe one vocalization, rather than an entire recording. We store paths and timestamps here; the audio samples are loaded later.
    examples = []

    # Select the individual folders for the configured calls or songs dataset. Sorting gives us a consistent processing order across runs.
    folders = sorted(
        path
        for path in DATASET_DIR.iterdir()
        if path.is_dir() and path.name.startswith(INDIVIDUAL_PREFIX) 
    )

    for folder in folders:
        individual_id = folder.name

        # Stop if we cannot link this folder to a metadata row; otherwise its examples would enter the dataset without the recording information.
        if individual_id not in metadata:
            raise ValueError(f"Missing metadata for {individual_id}")

        # Pair this individual's audio with the Raven table that tells us where each vocalization starts and ends within that recording.
        recording = find_named_file(
            folder / "Recordings", individual_id, ".wav"
        )
        annotation = find_named_file(
            folder / "Raven Pro Annotations", individual_id, ".txt"
        )

        # Read the audio header without loading the whole waveform into memory. Frames divided by frames per second gives the duration in seconds, which we need to check that annotations stay inside the recording.
        audio_info =sf.info(str(recording))
        recording_duration = audio_info.frames / audio_info.samplerate
        
        # Selection numbers must be unique within this annotation file. Reset the tracking set for each recording because numbers can repeat in different recordings.
        seen_selections = set()

        with annotation.open(
            "r", encoding="utf-8-sig", newline=""
        ) as file: 
            # Raven tables use tabs. Each row becomes a dictionary whose keys are the column headers, allowing us to access the times by name.

            reader = csv.DictReader(file, delimiter="\t")
            # These fields let us identify, locate, and label each example. ANNOTATION_COLUMN selects 'Call type' or 'Song type' via config.
            required = {
                "Selection", 
                "Begin Time (s)",
                "End Time (s)",
                ANNOTATION_COLUMN,
            }

            if not required.issubset(reader.fieldnames or []):
                raise ValueError(f"Missing annotation columns in {annotation}")

            for row in reader:
                # CSV values arrive as text. Convert times to numbers for validation and normalize selection IDs (for example, '001' becomes '1') so equivalent IDs are treated as duplicates.
                selection = str(int(row["Selection"]))
                start = float(row["Begin Time (s)"])
                end = float(row["End Time (s)"])
                vocalization_type = row[ANNOTATION_COLUMN].strip()

                # A repeated selection would produce the same example_id, making it ambiguous which annotation that example refers to.
                if selection in seen_selections:
                    raise ValueError(
                        f"Duplicate selection: {individual_id}/{selection}"
                    )

                # Add the selection to the seen selections.
                seen_selections.add(selection)

                # Reject NaN/infinite times, negative starts, empty or reversed intervals, and intervals extending beyond the audio file. This prevents invalid crops when the training loader reads audio.
                if not(
                    math.isfinite(start)
                    and math.isfinite(end)
                    and 0<= start < end <= recording_duration
                ):

                    raise ValueError(
                        f"Invalid interval: {individual_id}/ {selection}, "
                        f"{start}-{end} seconds"
                    )

                # After stripping whitespace, an empty type means the annotation has no call/song category. Stop rather than save an unlabeled row.
                if not vocalization_type:
                    raise ValueError(
                        f"Missing type: {individual_id}/{selection}"
                    )

                # Join the vocalization's annotation to its recording metadata using the folder's individual ID as the common key.
                info = metadata[individual_id]

                # Save one manifest row for this interval. Combining the individual ID and selection distinguishes examples across recordings. Paths are relative to the project root, so moving the whole project does not leave machine-specific absolute paths behind. as_posix() writes paths with forward slashes consistently.
                examples.append({
                    "example_id": f"{individual_id}_{selection}",
                    "individual_id": individual_id,
                    "recording": recording.relative_to(PROJECT_DIR).as_posix(),
                    "annotation_file": (
                        annotation.relative_to(PROJECT_DIR).as_posix()
                    ),
                    "selection": selection,
                    "start_seconds": start,
                    "end_seconds": end,
                    "duration_seconds": end - start,
                    "vocalization_type": vocalization_type,
                    "population": info["Population"].strip(),
                    "recording_date": info["Date"].strip(),
                    "recorder": info["Recorder"].strip(),
                })

    # Fail explicitly if nothing was collected, instead of allowing later steps to create empty training, validation, and test manifests.
    if not examples:
        raise ValueError(f"No annotated examples found in {DATASET_DIR}")
    
    return examples

def assign_splits(examples):
    # Collect each ID once: we split birds rather than individual vocalizations, so all examples from one ID stay together. Sort before shuffling to make the starting order consistent even if the input rows arrive differently.
    individuals = sorted({row["individual_id"] for row in examples})

    # Require enough IDs to give each of the three splits at least one bird with the current 60/20/20 settings.
    if len(individuals) < 5:
        raise ValueError("At least five IDs are required for these splits.")

    # Shuffle with a local random generator. The same seed and ID list produce the same allocation without changing Python's global random state.
    random.Random(SEED).shuffle(individuals)

    # Convert fractions into whole numbers of IDs. These percentages apply to birds, so the percentages of vocalization rows may differ between splits.
    n_train = round(len(individuals) * TRAIN_FRACTION)
    n_validation = round(len(individuals) * VALIDATION_FRACTION)

    # Allocate consecutive portions of the shuffled list; test gets the remainder. A slice's second number is an ending position, not a number of elements.
    split_ids = {
        "train": individuals[:n_train],
        "validation": individuals[n_train:n_train + n_validation],
        "test": individuals[n_train + n_validation:],
    }

    # Reverse the grouping into a lookup such as ID -> 'train', so each vocalization row can receive its bird's split without searching all lists.
    split_by_id = {
        individual_id: split
        for split, ids in split_ids.items()
        for individual_id in ids
    }

    # Give training birds consecutive class numbers starting at zero, which the classifier can use as targets. Sorting keeps their numbering stable. Validation and test birds are unseen identities, so they receive no class. The comprehension below currently names the counter indec but reads index; those names must agree for this mapping to be created successfully.
    class_mapping = {
        individual_id: index
        for index, individual_id in enumerate(sorted(split_ids["train"]))
    }

    # Add the allocation to the original example dictionaries in place. An empty training class index marks an identity outside the training set; its embeddings will be evaluated through clustering rather than ID logits.
    for row in examples:
        individual_id = row["individual_id"]
        row["split"] = split_by_id[individual_id]
        row["train_class_index"] = class_mapping.get(individual_id, "")

    return split_ids, class_mapping

class BirdDataset(Dataset):
    def __init__(self, manifest_path, preprocessor):
        # Read the manifest without converting empty validation/test targets
        # into NaN. Their individual IDs remain available for clustering scores.
        self.examples = pd.read_csv(manifest_path, keep_default_na=False)
        self.preprocessor = preprocessor

        if self.examples.empty:
            raise ValueError(f"Empty manifest: {manifest_path}")

        # Augmentation is enabled only for the training manifest.
        splits = set(self.examples["split"])

        if len(splits)!=1:
            raise ValueError("Pass one split's manifest at a time")


        self.bypass_augmentations = splits != {"train"}

        clip_duration = preprocessor.sample_duration
        recording_durations = {}
        intervals = []

        for _, row in self.examples.iterrows():
            recording = PROJECT_DIR / row["recording"]

            # Read each recording's duration once, even when many annotated
            # vocalizations come from the same file.
    
            if recording not in recording_durations:
                info = sf.info(str(recording))
                recording_durations[recording] = (
                    info.frames / info.samplerate
                )

            recording_duration = recording_durations[recording]

            if recording_duration <clip_duration:
                raise ValueError(f"Recording shorter than requested clip: {recording}")


            # Center the fixed-duration input on the annotated vocalization.
            # Near a recording boundary, shift the window to keep it in bounds.

            center = (
                float(row["start_seconds"]) + float(row["end_seconds"])
            ) /2

            start = max(
                0,
                min(
                    center - clip_duration /2,
                    recording_duration - clip_duration,
                ),
            )

            intervals.append({
                "file": str(recording),
                "start_time": start,
                "end_time": start + clip_duration,
            })

        # OpenSoundscape uses this three-part index to locate audio intervals.
        # No label columns are needed here: we attach our target explicitly below.

        self.clip_df = pd.DataFrame(intervals).set_index(["file", "start_time", "end_time"])

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        row = self.examples.iloc[index]       
        
        # Build the audio request, then let the preprocessor load the waveform and turn it into the spectrogram stored in sample.data.
        sample= AudioSample.from_series(self.clip_df.iloc[index])

        sample = self.preprocessor.forward(
            sample,
            bypass_augmentations= self.bypass_augmentations,
        )

        # Preserve identifiers for matching embeddings back to annotations.

        sample.clip_id = row["example_id"]
        sample.individual_id = row["individual_id"]

        # Only training individuals have classification targets.
        # Never use the held-out marker -1 in the classification loss.
        
        target = row["train_class_index"]
        sample.target = int(target) if target != "" else -1

        return sample

class BirdNETFeatureDataset(Dataset):
    def __init__(self, manifest_path, embeddings_dir):
        self.examples = pd.read_csv(manifest_path, keep_default_na=False)
        self.embeddings_dir = Path(embeddings_dir)

        if self.examples.empty:
            raise ValueError(f"Empty manifest: {manifest_path}")

        if len(set(self.examples["split"])) !=1:
            raise ValueError("Pass one split's manifest at a time")


    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        row = self.examples.iloc[index]

        feature_path = (
            self.embeddings_dir
            / row["individual_id"]
            / f"call_{int(row['selection']):04d}.npy"
        )

        vector = np.load(feature_path, allow_pickle=False)

        if vector.shape != (1024,):
            raise ValueError(
                f"Expected shape (1024,), got {vector.shape}"
                f"{feature_path}")

        features = torch.tensor(vector, dtype = torch.float32)

        if not torch.isfinite(features).all().item():
            raise ValueError(f"Non-finite features: {feature_path}")

        target_value = row["train_class_index"]

        if row["split"] == "train" and target_value == "":
            raise ValueError(
                f"Missing training target: {row['example_id']}"
            )

        target = int(target_value) if target_value != "" else -1

        return features, target

class PerchFeatureDataset(Dataset):
    def __init__(self, manifest_path, embeddings_dir, input_dim=1024):
        self.examples = pd.read_csv(manifest_path, keep_default_na=False)
        self.embeddings_dir = Path(embeddings_dir)
        self.input_dim = input_dim

        if self.examples.empty:
            raise ValueError(f"Empty manifest: {manifest_path}")
        
        if len(set(self.examples["split"])) !=1:
            raise ValueError("Pass one split's manifest at a time")
        
        
    def __len__(self):
        return len(self.examples)
        
    def __getitem__(self, index):
        row = self.examples.iloc[index]
        
        feature_path = (
            self.embeddings_dir
            / row["individual_id"]
            / f"call_{int(row['selection']):04d}.npy"
        )

        vector = np.load(feature_path, allow_pickle=False)

        if vector.shape != (self.input_dim,):
            raise ValueError(
                f"Expected shape ({self.input_dim},), "
                f"got {vector.shape}: {feature_path}"
        )

        features = torch.tensor(vector, dtype=torch.float32)

        if not torch.isfinite(features).all().item():
            raise ValueError(f"Non-finite features: {feature_path}")

        target_value = row["train_class_index"]

        if row["split"] == "train" and target_value == "":
            raise ValueError(
                f"Missing training target: {row['example_id']}"
            )

        target = int(target_value) if target_value != "" else -1

        return features, target

        
    
def main(): 

    # Protect saved experiment splits from being replaced accidentally. Reusing fixed splits lets later model comparisons use the same birds.
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Outout file already exists. Inspect or archive it before generating new splits")

    # First validate annotations and audio headers, then assign whole IDs to splits. Both steps happen before creating any output files.
    examples = collect_examples()
    split_ids, class_mapping = assign_splits(examples)

    # Create the calls/songs output directory and any missing parent folders. Dictionary keys from the first example define the manifest's column order.
    OUTPUT_DIR.mkdir(parents = True)
    columns = list(examples[0])

    # Write a separate manifest for each split, containing only its examples. These CSVs point to audio intervals; they do not create cropped audio files.
    for split in ("train", "validation", "test"):
        rows = [row for row in examples if row["split"] == split]
        path = OUTPUT_DIR / f"{split}.csv"

        with path.open("w", encoding = "utf-8", newline="") as file: 
            # DictWriter places each dictionary value under its matching header. newline='' lets the CSV writer manage line endings on Windows.
            writer = csv.DictWriter(file, fieldnames=columns)
            
            # The header should be written through the existing writer object. 
            writer.writeheader()
            writer.writerows(rows)

        print(f"{split}: {len(split_ids[split])} IDs, {len(rows)} examples.")

    # Record how this dataset was prepared so we can interpret and reproduce it. Requested fractions describe the intended allocation; example_counts records the actual number of vocalizations. Save ID membership and class numbers too.
    summary = {
        "vocalization": VOCALIZATION,
        "seed": SEED,
        "requested_fractions": {
            "train": TRAIN_FRACTION,
            "validation": VALIDATION_FRACTION,
            "test": 1 - TRAIN_FRACTION - VALIDATION_FRACTION,
        },
        "split_ids": {
            split: sorted(ids) for split, ids in split_ids.items()
        },
        "training_class_mapping": class_mapping,
        "example_counts": dict(Counter(row["split"] for row in examples)),
        "path_base": "project root",
        "identity_assumption": (
            "Each dataset ID represents a distinct individual."
        ),
    }

    # Represent the nested summary as two columns: a setting name and its value. Each nested dictionary entry becomes its own row rather than being written as a Python dictionary inside one cell.
    with (OUTPUT_DIR / "summary.csv").open("w", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["setting", "value"])

        for key, value in summary.items():
            if isinstance(value, dict):
                for nested_key, nested_value in value.items():
                    # Join each split's IDs into one cell. Semicolons separate the IDs within that cell; commas still separate CSV columns.
                    if isinstance(nested_value, list):
                        nested_value = ";".join(
                            str(item) for item in nested_value
                        )

                    # Keep the parent key so names remain meaningful, for example requested_fractions.train versus split_ids.train.

                    writer.writerow([f"{key}.{nested_key}", nested_value])
            else:
                # Simple values such as the seed need no flattening.
                writer.writerow([key, value])

    print(f"Saved manifests to {OUTPUT_DIR}")

if __name__ == "__main__":
    main()

