from math import gcd #greatest common divisor 

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

from pipeline_config import PROJECT_DIR

class BirdNETAudioDataset:
    """Load annotated waveforms using an existing split manifest."""

    def __init__(self, manifest_path, sample_rate, input_samples):
        # Read empty held-out class indices as "", rather than NaN.

        self.examples = pd.read_csv(
            manifest_path,
            keep_default_na=False,
        )

        # These values must match the loaded BirdNET model.
        self.sample_rate = int(sample_rate)
        self.input_samples = int(input_samples)

        if self.sample_rate <= 0 or self.input_samples <= 0:
            raise ValueError("Sample rate and input length must be positive.")

        if self.examples.empty:
            raise ValueError(f"Empty manifest: {manifest_path}")

        # Columns needed to locate audio and construct training targets.
        required = {
            "example_id",
            "individual_id",
            "recording",
            "start_seconds",
            "end_seconds",
            "split",
            "train_class_index",
        }

        missing = required - set(self.examples.columns)

        if missing:
            raise ValueError(f"Missing manifest columns: {sorted(missing)}")

        # Keep each dataset restricted to one split.
        splits = set(self.examples["split"])

        if len(splits) != 1:
            raise ValueError("Pass one split's manifest at a time.")

        self.split = next(iter(splits))

        if self.split not in {"train", "validation", "test"}:
            raise ValueError(f"Unknown split: {self.split}")

        if self.examples["example_id"].duplicated().any():
            raise ValueError("Manifest contains duplicate example IDs.")

        # Training examples must have classification targets.
        if self.split == "train":
            if self.examples["train_class_index"].eq("").any():
                raise ValueError("A training example has no class index.")

    def __len__(self):
        # Number of annotated calls in this split.
        return len(self.examples)

    def __getitem__(self, index):
        # Retrieve the manifest row for this call.
        row = self.examples.iloc[index]

        # Resolve the recording path relative to the project directory.
        recording_path = PROJECT_DIR / row["recording"]

        start = float(row["start_seconds"])
        end = float(row["end_seconds"])

        if not (np.isfinite(start) and np.isfinite(end)):
            raise ValueError(f"Non-finite interval: {row['example_id']}")

        if not 0 <= start < end:
            raise ValueError(f"Invalid interval: {row['example_id']}")

        # Open the recording without loading the complete file.
        with sf.SoundFile(str(recording_path)) as audio:
            original_rate = audio.samplerate

            # Convert annotation times into recording sample indices.
            start_frame = round(start * original_rate)
            end_frame = round(end * original_rate)

            if not 0 <= start_frame < end_frame <= len(audio):
                raise ValueError(
                    f"Interval outside recording: {row['example_id']}"
            )

            # Read only this annotated interval.
            audio.seek(start_frame)

            waveform = audio.read(
                frames=end_frame - start_frame,
                dtype="float32",
                always_2d=True,
            )

        # Average channels to produce a mono waveform.
        waveform = waveform.mean(axis=1)

        # Resample only when the recording rate differs from BirdNET's.
        if original_rate != self.sample_rate:
            divisor = gcd(original_rate, self.sample_rate)

            waveform = resample_poly(
                waveform,
                up=self.sample_rate // divisor,
                down=original_rate // divisor,
            )

        waveform = np.asarray(waveform, dtype=np.float32)

        if waveform.size == 0 or not np.isfinite(waveform).all():
            raise ValueError(f"Invalid waveform: {row['example_id']}")

        # Do not silently discard audio from long annotations.
        if waveform.size > self.input_samples:
            raise ValueError(
                f"{row['example_id']} has {waveform.size} samples, "
                f"but BirdNET accepts {self.input_samples}. "
                "A windowing policy is required for this interval."
            )

        # Pad at the end, matching the existing cached-feature extraction.
        waveform = np.pad(
            waveform,
            (0, self.input_samples - waveform.size),
        )

        # Only training birds have classifier targets.
        target_value = row["train_class_index"]
        target = int(target_value) if target_value != "" else -1

        if self.split == "train" and target < 0:
            raise ValueError(f"Invalid training target: {row['example_id']}")

        return waveform, np.int32(target)