"""
Primary LLM: Google Gemini via LangChain.
"""

from langchain_google_genai import ChatGoogleGenerativeAI

from config.settings import (
    GOOGLE_API_KEY,
    GEMINI_MODEL,
    GEMINI_TEMPERATURE,
    GEMINI_MAX_TOKENS,
)
from src.logger import get_logger

log = get_logger(__name__)


def get_gemini_llm() -> ChatGoogleGenerativeAI:
    """Return a configured Gemini LLM instance."""
    if not GOOGLE_API_KEY:
        raise ValueError(
            "GOOGLE_API_KEY is not set. "
            "Add it to your .env file or environment variables."
        )

    log.info("Initializing Gemini LLM: %s", GEMINI_MODEL)
    llm = ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=GOOGLE_API_KEY,
        temperature=GEMINI_TEMPERATURE,
        max_output_tokens=GEMINI_MAX_TOKENS,
        convert_system_message_to_human=True,
    )
    log.info("Gemini LLM ready")
    return llm
