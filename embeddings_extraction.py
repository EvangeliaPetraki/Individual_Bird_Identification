from pathlib import Path
from math import gcd
import csv
import numpy as np

import soundfile as sf #library for reading and writing sound files

from scipy.signal import resample_poly #this function chages the sample rate of a waveform using filtering and resampling

from perch_hoplite.zoo import model_configs #imports the module that provides predefined model configurations and loading functions

from pipeline_config import MODEL_NAME, DATASET_DIR, EMBEDDINGS_DIR, INDIVIDUAL_PREFIX, FILENAME_PREFIX, ANNOTATION_COLUMN


# TARGET_SR = 32000 #this is given in the model configuration, and it is the sample rate that the model expects. The audio will be resampled to this sample rate if it is not already at this sample rate.
# WINDOW_SAMPLES = 5*TARGET_SR #this is the number of samples in the window that will be used for the model. It is calculated as 5 seconds multiplied by the target sample rate. This means that the model will process 5 seconds of audio at a time.


MODEL_PRESENT = model_configs.get_preset_model_config(MODEL_NAME)
TARGET_SR = int(MODEL_PRESENT.model_config.sample_rate)
WINDOW_SECONDS = float(MODEL_PRESENT.model_config.window_size_s)
WINDOW_SAMPLES = round(WINDOW_SECONDS * TARGET_SR)

def read_interval(path: Path, start_seconds: float, end_seconds: float) -> np.ndarray:
    """Read an interval, convert to mono, and resample to the target sample rate."""

    if end_seconds<=start_seconds:
        raise ValueError("END_SECONDS must be greater than START_SECONDS")

    with sf.SoundFile(str(path)) as audio:

        original_sr = audio.samplerate #get the original sample rate of the audio file

        start_frame = round(start_seconds * original_sr) #calculate the starting frame of the audio file based on the start time in seconds and the original sample rate. The starting frame is the index of the first sample to read from the audio file. It is calculated by multiplying the start time in seconds by the original sample rate and rounding to the nearest integer. This gives us the index of the first sample to read from the audio file.

        end_frame = min(round(end_seconds * original_sr), len(audio)
        ) #calculate the ending frame of the audio file based on the end time in seconds and the original sample rate. The ending frame is the index of the last sample to read from the audio file. It is calculated by multiplying the end time in seconds by the original sample rate and rounding to the nearest integer. The min function is used to ensure that the ending frame does not exceed the length of the audio file.

        if (start_frame <0 or start_frame >= end_frame):
            raise ValueError("Selected interval is outside the audio file.") # check if the starting frame is less than 0 or greater than or equal to the ending frame. If either of these conditions is true, it means that the selected interval is outside the audio file, and a ValueError is raised.

        audio.seek(start_frame) #set the position of the audio file to the starting frame. This is done so that the next read operation will start from the correct position in the audio file.

        waveform = audio.read(
            end_frame - start_frame, 
            dtype="float32",
            always_2d=True,
        ) # read the audio data from the audio file starting from the starting frame and ending at the ending frame. The number of samples to read is calculated as the difference between the ending frame and the starting frame. The dtype parameter specifies that the audio data should be read as 32-bit floating point numbers. The always_2d parameter ensures that the returned waveform is always a 2D array, even if the audio file has only one channel.
   
        waveform = waveform.mean(axis=1) # convert the waveform to mono by averaging the channels. This is done by taking the mean of the waveform along the second axis (axis=1), which corresponds to the channels. The resulting waveform will have a single channel.

        if original_sr != TARGET_SR: #check if the original sample rate is different from the target sample rate. If they are different, the waveform needs to be resampled to the target sample rate.
       
            divisor = gcd(original_sr, TARGET_SR) #calculate the greatest common divisor (GCD) of the original sample rate and the target sample rate. The GCD is used to determine the upsampling and downsampling factors for resampling the waveform.

            waveform = resample_poly(
                waveform,
                TARGET_SR // divisor, #upsampling factor,
                original_sr // divisor, #downsampling factor,

            ) #resample the waveform using the resample_poly function from the scipy.signal module. The upsampling factor is calculated as the target sample rate divided by the GCD, and the downsampling factor is calculated as the original sample rate divided by the GCD. This ensures that the waveform is resampled to the target sample rate while preserving the original audio quality.

        waveform = np.asarray(waveform, dtype="float32") #convert the waveform to a numpy array with a data type of 32-bit floating point numbers. This ensures that the waveform is in the correct format for further processing.

        if not np.isfinite(waveform).all(): #check if all the values in the waveform are finite (i.e., not NaN or infinite). If any value is not finite, a ValueError is raised.

            raise ValueError("Waveform contains NaN or infinite values.")
       
        return waveform     

def extract_embedding(model, waveform: np.ndarray) -> np.ndarray:
    """Average embeddings across nonoverlapping model-sized windows."""
    if waveform.size ==0:
        raise ValueError("Waveform is empty.")
   
    vectors = []
   
    for start in range(0, len(waveform), WINDOW_SAMPLES): #iterate over the waveform in steps of WINDOW_SAMPLES (5 seconds of audio). The start variable represents the starting index of each window.
    
        window = waveform[start:start + WINDOW_SAMPLES] #extract a window of audio from the waveform starting at the current start index and ending at start + WINDOW_SAMPLES. This gives us a segment of audio that is 5 seconds long.
        
        if len(window) < WINDOW_SAMPLES: #check if the length of the window is less than WINDOW_SAMPLES. If it is, it means that we have reached the end of the waveform and there are not enough samples left to form a complete window. in this case, we pad the window with zeros to make it the correct length.
            
            window = np.pad(
                window, (0, WINDOW_SAMPLES - len(window)), 
            )

        output = model.embed(window.astype("float32")) #convert the window to a 32-bit floating point numpy array and pass it to the model's embed method to extract the embedding vector for the window. The output is a vector representation of the audio in the window.

        if output.embeddings is None: #check if the embeddings attribute of the output is None. If it is, it means that the model failed to extract an embedding for the window, and a ValueError is raised.
            
            raise ValueError("Model failed to extract embedding.")

        embeddings = np.asarray(output.embeddings) #convert the embeddings to a numpy array. This ensures that the embeddings are in the correct format for further processing.

        embeddings = embeddings.reshape(-1, embeddings.shape[-1]) #reshape the embeddings to have a shape of (num_windows, embedding_dim), where num_windows is the number of windows processed and embedding_dim is the dimensionality of the embedding vector. This allows us to average the embeddings across all windows.

        vectors.append(embeddings.mean(axis=0)) #calculate the mean of the embeddings along the first axis (axis=0), which corresponds to the different windows. This gives us a single embedding vector that represents the average of all the embeddings extracted from the windows. The resulting vector is appended to the vectors list.
        
    vector = np.stack(vectors).mean(axis=0).astype(np.float32) #stack the vectors in the vectors list into a single numpy array and calculate the mean along the first axis (axis=0). This gives us a single embedding vector that represents the average of all the embeddings extracted from the windows across the entire waveform.

    if not np.isfinite(vector).all():
        raise ValueError("Embedding vector contains NaN or infinite values.") #check if all the values in the final embedding vector are finite (i.e., not NaN or infinite). If any value is not finite, a ValueError is raised.

    return vector #return the final embedding vector, which is a numpy array of shape (embedding_dim,) and represents the average embedding of the entire waveform.

def read_raven_annotations(path: Path, annotation_column):
    with path.open('r', encoding='utf-8-sig', newline='') as file: 
        reader = csv.DictReader(file, delimiter='\t')
        needed = {'Selection', 'Begin Time (s)', 'End Time (s)', annotation_column}

        if not needed.issubset(set(reader.fieldnames or [])):
            raise ValueError(f'Missing columns in {path}: {needed - set(reader.fieldnames or [])}') 
        yield from reader

def find_named_file(folder: Path, stem: str, suffix: str):
    matches = [p for p in folder.rglob('*')
               if p.is_file() and p.stem.casefold() == stem.casefold() and p.suffix.casefold() == suffix.casefold()]

    if len(matches) != 1:
        raise ValueError(f'Expected one {stem}{suffix} inside {folder}, found {len(matches)}: {matches}')

    return matches[0]
    
def main():

    OUTPUT_DIR = EMBEDDINGS_DIR
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True) # create the output directory and any necessary parent directories if they do not already exist. The exist_ok=True argument allows the function to succeed if the directory already exists.

    print(
        f"Loading {MODEL_NAME}: "
        f"{TARGET_SR} Hz, {WINDOW_SECONDS:g}-second windows",
        flush=True,
    )
    model = model_configs.load_model_by_name(MODEL_NAME) # load the requested model using the load_model_by_name function from the model_configs module. This function returns a model object that can be used for embedding extraction.

    # print("Loading Perch v2 CPU model...", flush=True)
    # model = model_configs.load_model_by_name("perch_v2_cpu") # load the Perch v2 CPU model using the load_model_by_name function from the model_configs module. This function returns a model object that can be used for embedding extraction.

    manifest_path = OUTPUT_DIR / 'metadata.csv'
    columns = ['embedding_file', 'individual_id', 'recording', 'annotation_file','selection', 'start_seconds', 'end_seconds', 'duration_seconds','vocalization_type', 'low_freq_hz', 'high_freq_hz', 'channel']

    columns = ["model_name"] + columns
    
    with manifest_path.open('w', encoding= 'utf-8', newline='') as manifest: 
        writer = csv.DictWriter(manifest, fieldnames=columns)
        writer.writeheader()
        for folder in sorted(DATASET_DIR.iterdir()):
            if not folder.is_dir() or not folder.name.startswith(INDIVIDUAL_PREFIX):
                continue

            try:
                recordings_dir = folder / 'Recordings'
                raven_dir = folder / 'Raven Pro Annotations'

                if not recordings_dir.is_dir() or not raven_dir.is_dir():
                    raise ValueError('Missing Recordings or Raven Pro Annotations directory')
                
                wav_path = find_named_file(recordings_dir, folder.name, '.wav')
                annotation_path = find_named_file(raven_dir, folder.name, '.txt')

            except ValueError as exc:
                print(f'SKIP {folder.name}: {exc}', flush=True)
                continue

            individual_out = OUTPUT_DIR / folder.name
            individual_out.mkdir(exist_ok=True)

            for row in read_raven_annotations(annotation_path, ANNOTATION_COLUMN):
                start = float(row['Begin Time (s)'])
                end = float(row['End Time (s)'])
                selection = row['Selection'].strip()
                output_path = individual_out / f"{FILENAME_PREFIX}_{int(selection):04d}.npy"

                try:
                    if not output_path.exists():
                        waveform = read_interval(wav_path, start, end)  # read the audio data from the source (either bytes or a file path) and extract the waveform for the interval defined by start and end (seconds). The resulting waveform is a 1D numpy array of audio samples.

                        vector = extract_embedding(model, waveform) # extract the embedding vector for the loaded waveform using the extract_embedding function. The resulting vector is a 1D numpy array representing the average embedding of the entire waveform.

                        np.save(output_path,vector) # save the extracted embedding vector to a file in the output directory using the numpy save function. The file is named according to the filename created in the previous step. This allows the embedding vector to be easily loaded and used in future analyses or applications.

                    writer.writerow({
                        "model_name": MODEL_NAME,
                        'embedding_file': str(output_path.relative_to(OUTPUT_DIR)),
                        'individual_id': folder.name,
                        'recording': str(wav_path),
                        'annotation_file': str(annotation_path),
                        'selection': selection,
                        'start_seconds': start,
                        'end_seconds': end,
                        'duration_seconds': end-start,
                        'vocalization_type': row[ANNOTATION_COLUMN].strip(),
                        'low_freq_hz': row.get('Low Freq (Hz)', ''),
                        'high_freq_hz': row.get('High Freq (Hz)', ''),
                        'channel': row.get('Channel', ''),
                    })

                    manifest.flush() # flush the manifest file to ensure that all data is written to disk. This is important to prevent data loss in case of unexpected interruptions during processing.
                    
                    print(f'{folder.name} vocalization {selection}: saved {output_path}, flush = True')

                except Exception as exc:
                    print(
                        f"FAILED {folder.name}, vocalization {selection}: "
                        f"{type(exc).__name__}: {exc}",
                        flush=True,
                    )


if __name__ == "__main__":
    main()