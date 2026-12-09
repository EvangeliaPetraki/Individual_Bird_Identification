from pathlib import Path

# PROJECT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = Path(__file__).resolve().parent.parent

# MODEL_NAME = "birdnet_V2.4"
MODEL_NAME = "birdnet_full"
# MODEL_NAME = "perch_v2_cpu"

# VOCALIZATION = "Song"
VOCALIZATION = "Call"

if VOCALIZATION == "Call":
    dataset_name = "Call"
    INDIVIDUAL_PREFIX = "DL_C"
    ANNOTATION_COLUMN = "Call type"
    FILENAME_PREFIX = "call"

elif VOCALIZATION == "Song":
    dataset_name = "Song"
    INDIVIDUAL_PREFIX = "DL_S"
    ANNOTATION_COLUMN = "Song type"
    FILENAME_PREFIX = "song"

else:
    raise ValueError("Choose 'calls' or 'songs'")

DATASET_DIR = PROJECT_DIR / "Data" / dataset_name
EMBEDDINGS_DIR = PROJECT_DIR / f"{dataset_name} Embeddings" / MODEL_NAME
ANALYSIS_DIR = PROJECT_DIR / "Analysis" / MODEL_NAME / dataset_name

DISABLE_AUGMENTATIONS = False