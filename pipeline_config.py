from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent

MODEL_NAME = "birdnet_V2.4"
# MODEL_NAME = "perch_v2_cpu"


DATASET_DIR = PROJECT_DIR / "Data" / "Call"

EMBEDDINGS_DIR = PROJECT_DIR / "Call Embeddings" / MODEL_NAME
ANALYSIS_DIR = PROJECT_DIR / "Analysis" / MODEL_NAME