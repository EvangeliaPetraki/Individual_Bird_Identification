# Bird Identification — Passerine

Research pipeline for extracting audio embeddings from annotated passerine
calls and exploring variation across individuals, call types, and populations.

The pipeline supports Perch v2 and BirdNET v2.4 through Perch-Hoplite.
Embeddings and analysis results are stored separately for each model.

## Pipeline

1. `embeddings_extraction.py` reads annotated call intervals, resamples
   audio, and extracts one embedding per call by averaging window embeddings.
2. `metadata_csv_creation.py` combines the embedding manifest with
   recording and population metadata.
3. `cosine_sim.py` calculates cosine similarities and produces summary
   tables and plots.
4. `hdbscan.py` explores clustering using normalized embeddings and PCA.

`pipeline_config.py` defines the selected model and shared paths.

## Data layout

Place the dataset in the following structure:

```text
Data/
├── Metadata.csv
└── Call/
    └── DL_C1/
        ├── Recordings/
        │   └── DL_C1.WAV
        └── Raven Pro Annotations/
            └── DL_C1.txt
```

Repeat the individual folder structure for each recording.

Raven annotation files must be tab-separated and contain:

- `Selection`
- `Begin Time (s)`
- `End Time (s)`
- `Call type`

`Data/Metadata.csv` must be semicolon-separated and contain:
`ID`, `Population`, `Date`, `Recorder`, `X`, and `Y`.

## Environment

Use a Python environment with:

- NumPy
- SciPy
- SoundFile
- pandas
- Matplotlib
- scikit-learn with `sklearn.cluster.HDBSCAN` support
- Perch-Hoplite and its TensorFlow dependencies
- datasets and fsspec, which are currently imported by the extraction script

Model loading requires access to the model's remote storage.

On Windows, the BirdNET loader in some Perch-Hoplite versions may fail
when reopening a temporary model file. Loading the TFLite model through
`model_content` instead of a temporary filename avoids that issue.

## Configuration

Select the model in `pipeline_config.py`:

```python
MODEL_NAME = "birdnet_V2.4"
# MODEL_NAME = "perch_v2_cpu"
```

Audio sample rate and window length are read from the selected model preset.

## Run

From the project directory:

```powershell
python run_pipeline.py
```

The runner currently executes extraction, metadata creation, and cosine
similarity analysis. To include clustering, uncomment this line in
`run_pipeline.py`:

```python
hdbscan.main()
```

Scripts can also be run individually:

```powershell
python embeddings_extraction.py
python metadata_csv_creation.py
python cosine_sim.py
python hdbscan.py
```

## Outputs

```text
Call Embeddings/
└── <model_name>/
    ├── metadata.csv
    └── <individual_id>/
        └── call_<selection>.npy

Analysis/
└── <model_name>/
    ├── analysis_table.csv
    ├── Cosine_Similarity/
    └── HDBSCAN/
```

Existing embedding files are skipped during extraction. If audio,
annotations, or extraction settings change, remove the affected embeddings
before rerunning.

Embedding vectors from different models belong to different feature spaces;
calculate similarities separately for each model.

The dataset, generated embeddings, and analysis results are excluded from Git.