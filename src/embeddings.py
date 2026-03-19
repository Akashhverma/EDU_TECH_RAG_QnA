"""
Embedding layer for the Edutech QA system.
Uses Sentence Transformers via LangChain with local caching.
"""

from langchain_huggingface import HuggingFaceEmbeddings

from config.settings import EMBEDDING_MODEL_NAME, EMBEDDING_CACHE_DIR
from src.logger import get_logger

log = get_logger(__name__)

_embedding_model = None


def get_embeddings() -> HuggingFaceEmbeddings:
    """
    Return a cached HuggingFaceEmbeddings instance.
    Downloads the model on first call, then reuses.
    """
    global _embedding_model

    if _embedding_model is not None:
        return _embedding_model

    log.info("Loading embedding model: %s", EMBEDDING_MODEL_NAME)
    EMBEDDING_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    _embedding_model = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        cache_folder=str(EMBEDDING_CACHE_DIR),
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True, "batch_size": 64},
    )

    log.info("Embedding model loaded successfully")
    return _embedding_model
