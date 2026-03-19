"""
Fallback LLM: HuggingFace Inference API via LangChain.
Used when the primary LLM (Gemini / GitHub) is unavailable.
"""

from langchain_huggingface import HuggingFaceEndpoint

from config.settings import HF_API_TOKEN, HF_MODEL
from src.logger import get_logger

log = get_logger(__name__)


def get_huggingface_llm() -> HuggingFaceEndpoint:
    """Return a HuggingFace Inference API LLM."""
    if not HF_API_TOKEN:
        raise ValueError(
            "HF_API_TOKEN is not set. "
            "Get a free token at https://huggingface.co/settings/tokens "
            "and add it to your .env file."
        )

    log.info("Initializing HuggingFace fallback LLM: %s", HF_MODEL)
    llm = HuggingFaceEndpoint(
        repo_id=HF_MODEL,
        huggingfacehub_api_token=HF_API_TOKEN,
        temperature=0.3,
        max_new_tokens=512,
    )
    log.info("HuggingFace fallback LLM ready")
    return llm
