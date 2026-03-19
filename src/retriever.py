"""
Retrieval layer for the Edutech QA system.
Wraps the FAISS vector store as a LangChain retriever.
"""

from langchain_core.vectorstores import VectorStoreRetriever

from config.settings import TOP_K
from src.vector_store import load_vector_store
from src.logger import get_logger

log = get_logger(__name__)


def get_retriever() -> VectorStoreRetriever:
    """Return a retriever backed by the FAISS vector store."""
    store = load_vector_store()
    retriever = store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K},
    )
    log.info("Retriever ready (top_k=%d)", TOP_K)
    return retriever
