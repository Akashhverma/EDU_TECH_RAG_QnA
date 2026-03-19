"""
Data loader and preprocessing for the Edutech QA system.
Loads Q&A pairs from JSON, preprocesses text, and creates LangChain Documents.
"""

import json
import re
from pathlib import Path
from typing import Optional

from langchain_core.documents import Document

from config.settings import DATASET_PATH
from src.logger import get_logger

log = get_logger(__name__)


def load_raw_data(path: Optional[Path] = None) -> list[dict]:
    """Load raw Q&A pairs from a JSON file."""
    path = path or DATASET_PATH
    log.info("Loading dataset from %s", path)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    log.info("Loaded %d Q&A pairs", len(data))
    return data


def clean_text(text: str) -> str:
    """Basic text cleaning: normalize whitespace."""
    text = re.sub(r"\s+", " ", text).strip()
    return text


def qa_to_documents(data: list[dict]) -> list[Document]:
    """
    Convert Q&A pairs into LangChain Document objects.
    Each document's page_content combines question and answer for dense retrieval.
    Metadata stores the original fields for display.
    """
    documents = []
    for item in data:
        question = clean_text(item.get("question", ""))
        answer = clean_text(item.get("answer", ""))
        subject = item.get("subject", "General")
        doc_id = item.get("id", 0)

        page_content = f"Subject: {subject}\nQuestion: {question}\nAnswer: {answer}"

        doc = Document(
            page_content=page_content,
            metadata={
                "id": doc_id,
                "subject": subject,
                "question": question,
                "answer": answer,
            },
        )
        documents.append(doc)

    log.info("Created %d LangChain documents", len(documents))
    return documents


def load_documents(path: Optional[Path] = None) -> list[Document]:
    """Full pipeline: load JSON → clean → convert to Documents."""
    raw = load_raw_data(path)
    return qa_to_documents(raw)
