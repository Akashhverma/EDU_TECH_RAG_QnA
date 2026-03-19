"""
Centralized configuration for the Edutech QA system.
Loads settings from environment variables with sensible defaults.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Paths ───────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATASET_PATH = DATA_DIR / "dataset.json"
FAISS_INDEX_DIR = DATA_DIR / "faiss_index"
EMBEDDING_CACHE_DIR = DATA_DIR / "embedding_cache"
LOG_DIR = BASE_DIR / "logs"

# ── Embedding Model ────────────────────────────────────────────────────
EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
EMBEDDING_DIMENSION = 384  # all-MiniLM-L6-v2 output dimension

# ── FAISS / Retrieval ──────────────────────────────────────────────────
TOP_K = int(os.getenv("TOP_K", "4"))

# ── LLM Selection ──────────────────────────────────────────────────────
# Which LLM to try first: "gemini" | "github" | "huggingface"
PRIMARY_LLM = os.getenv("PRIMARY_LLM", "gemini")

# ── Google Gemini ──────────────────────────────────────────────────────
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
GEMINI_TEMPERATURE = float(os.getenv("GEMINI_TEMPERATURE", "0.3"))
GEMINI_MAX_TOKENS = int(os.getenv("GEMINI_MAX_TOKENS", "1024"))

# ── GitHub Copilot / GitHub Models ─────────────────────────────────────
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")
GITHUB_MODEL = os.getenv("GITHUB_MODEL", "openai/gpt-4o-mini")
GITHUB_API_BASE = os.getenv(
    "GITHUB_API_BASE", "https://models.inference.ai.azure.com"
)

# ── HuggingFace Fallback ──────────────────────────────────────────────
HF_API_TOKEN = os.getenv("HF_API_TOKEN", "")
HF_MODEL = os.getenv("HF_MODEL", "google/flan-t5-large")

# ── Chat Memory ────────────────────────────────────────────────────────
MEMORY_KEY = "chat_history"
MEMORY_MAX_TOKENS = int(os.getenv("MEMORY_MAX_TOKENS", "2000"))

# ── Logging ────────────────────────────────────────────────────────────
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
