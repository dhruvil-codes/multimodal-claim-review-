import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Base directories
SRC_DIR = Path(__file__).resolve().parent
CODE_DIR = SRC_DIR.parent
REPO_ROOT = CODE_DIR.parent

# Dataset paths
DATASET_DIR = REPO_ROOT / "dataset"
USER_HISTORY_PATH = DATASET_DIR / "user_history.csv"
EVIDENCE_REQUIREMENTS_PATH = DATASET_DIR / "evidence_requirements.csv"
CLAIMS_PATH = DATASET_DIR / "claims.csv"
SAMPLE_CLAIMS_PATH = DATASET_DIR / "sample_claims.csv"
IMAGES_DIR = DATASET_DIR / "images"

# Cache directories
CACHE_DIR = CODE_DIR / "cache"
VISION_CACHE_DIR = CACHE_DIR / "vision"

# Default Output Path
DEFAULT_OUTPUT_PATH = REPO_ROOT / "output.csv"

# Model Provider configurations
MODEL_PROVIDER = os.getenv("MODEL_PROVIDER", "openai")
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4o-mini")

# Gemini configurations
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")

# OpenAI configurations
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")


# Concurrency limits
CONCURRENCY_SEMAPHORE_LIMIT = int(os.getenv("CONCURRENCY_SEMAPHORE_LIMIT", "5"))

# Ensure directories exist
os.makedirs(VISION_CACHE_DIR, exist_ok=True)
