"""
FAISS vector store for the Edutech QA system.
Builds, saves, and loads the FAISS index from LangChain Documents.
"""

from pathlib import Path
from typing import Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from config.settings import FAISS_INDEX_DIR
from src.embeddings import get_embeddings
from src.logger import get_logger

log = get_logger(__name__)

_vector_store: Optional[FAISS] = None


def build_vector_store(documents: list[Document]) -> FAISS:
    """Create a FAISS index from documents and persist to disk."""
    global _vector_store

    log.info("Building FAISS index from %d documents", len(documents))
    embeddings = get_embeddings()

    _vector_store = FAISS.from_documents(documents, embeddings)

    FAISS_INDEX_DIR.mkdir(parents=True, exist_ok=True)
    _vector_store.save_local(str(FAISS_INDEX_DIR))
    log.info("FAISS index saved to %s", FAISS_INDEX_DIR)

    return _vector_store


def load_vector_store() -> FAISS:
    """Load the FAISS index from disk, or build it if missing."""
    global _vector_store

    if _vector_store is not None:
        return _vector_store

    index_path = Path(FAISS_INDEX_DIR)
    if index_path.exists() and (index_path / "index.faiss").exists():
        log.info("Loading existing FAISS index from %s", FAISS_INDEX_DIR)
        embeddings = get_embeddings()
        _vector_store = FAISS.load_local(
            str(FAISS_INDEX_DIR),
            embeddings,
            allow_dangerous_deserialization=True,
        )
        log.info("FAISS index loaded successfully")
    else:
        log.info("No existing index found — building from dataset")
        from src.data_loader import load_documents

        docs = load_documents()
        _vector_store = build_vector_store(docs)

    return _vector_store
