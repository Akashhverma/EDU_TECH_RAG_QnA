"""
GitHub Copilot / GitHub Models LLM integration.

Uses the GitHub Models inference endpoint (models.inference.ai.azure.com)
which is accessible with a GitHub personal access token (classic).
The endpoint is OpenAI-compatible, so we use ChatOpenAI from LangChain.
"""

from langchain_openai import ChatOpenAI

from config.settings import GITHUB_TOKEN, GITHUB_MODEL, GITHUB_API_BASE
from src.logger import get_logger

log = get_logger(__name__)


def get_github_llm() -> ChatOpenAI:
    """
    Return an LLM backed by GitHub Models.

    GitHub Models provides access to GPT-4o, GPT-4o-mini, Mistral, Llama,
    and other models via an OpenAI-compatible API.

    Requirements:
        - A GitHub personal access token (classic) with `copilot` scope,
          OR a token with access to GitHub Models (beta).
        - Set GITHUB_TOKEN in your .env file.
    """
    if not GITHUB_TOKEN:
        raise ValueError(
            "GITHUB_TOKEN is not set. "
            "Add your GitHub personal access token (classic) to your .env file.\n"
            "  1. Go to https://github.com/settings/tokens\n"
            "  2. Generate a classic token with 'copilot' scope\n"
            "  3. Set GITHUB_TOKEN=ghp_... in .env"
        )

    log.info("Initializing GitHub Models LLM: %s", GITHUB_MODEL)
    llm = ChatOpenAI(
        model=GITHUB_MODEL,
        api_key=GITHUB_TOKEN,
        base_url=GITHUB_API_BASE,
        temperature=0.3,
        max_tokens=1024,
    )
    log.info("GitHub Models LLM ready")
    return llm
