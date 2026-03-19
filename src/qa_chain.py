"""
QA Chain — the core orchestration for the Edutech QA system.

Builds a conversational RAG chain using LCEL (LangChain Expression Language):
  - FAISS-backed retriever
  - Primary LLM (Gemini or GitHub Models)
  - Automatic fallback to HuggingFace on failure
  - Chat history memory buffer
  - Custom prompt engineering
"""

from operator import itemgetter
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.language_models import BaseChatModel, BaseLLM
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser

from config.settings import PRIMARY_LLM
from src.retriever import get_retriever
from src.logger import get_logger

log = get_logger(__name__)


# ── Prompt Engineering ──────────────────────────────────────────────────

# Contextualize question prompt (reformulate based on history)
CONTEXTUALIZE_SYSTEM_PROMPT = """Given a chat history and the latest user question \
which might reference context in the chat history, formulate a standalone question \
which can be understood without the chat history. Do NOT answer the question, \
just reformulate it if needed and otherwise return it as is."""

contextualize_q_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", CONTEXTUALIZE_SYSTEM_PROMPT),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)

# Answer generation prompt
QA_SYSTEM_PROMPT = """You are an expert academic tutor specializing in Physics, \
Mathematics, Chemistry, and Computer Science. Your role is to provide clear, \
accurate, and educational answers.

Rules:
- Use the provided context to answer the question accurately.
- If the context contains the answer, use it and expand with your knowledge.
- If the context does not contain the answer, say so and provide your best answer.
- Explain concepts step-by-step when appropriate.
- Use formulas and examples to illustrate points.
- Keep answers concise but thorough.

Context from knowledge base:
{context}

Question: {input}"""

qa_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", QA_SYSTEM_PROMPT),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)


# ── LLM Resolution ─────────────────────────────────────────────────────

def _resolve_primary_llm() -> BaseChatModel | BaseLLM:
    """Instantiate the chosen primary LLM."""
    if PRIMARY_LLM == "github":
        from src.llm_github import get_github_llm
        return get_github_llm()
    elif PRIMARY_LLM == "gemini":
        from src.llm_primary import get_gemini_llm
        return get_gemini_llm()
    else:
        # Default to HuggingFace
        from src.llm_fallback import get_huggingface_llm
        return get_huggingface_llm()


def _resolve_fallback_llm() -> BaseChatModel | BaseLLM | None:
    """Instantiate the fallback LLM (HuggingFace), or None if already primary."""
    if PRIMARY_LLM == "huggingface":
        return None
    try:
        from src.llm_fallback import get_huggingface_llm
        return get_huggingface_llm()
    except Exception as e:
        log.warning("Failed to load fallback LLM: %s", e)
        return None


# ── Helper Functions ───────────────────────────────────────────────────

def _format_docs(docs):
    """Format retrieved documents as context string."""
    return "\n\n".join(doc.page_content for doc in docs)


def _create_history_aware_retriever(llm, retriever):
    """Create a retriever that reformulates questions based on chat history."""
    # Chain: history + question → reformulated question → retrieval
    contextualize_chain = contextualize_q_prompt | llm | StrOutputParser()

    def retrieve_with_history(inputs):
        chat_history = inputs.get("chat_history", [])
        question = inputs["input"]

        # If there's chat history, reformulate the question
        if chat_history:
            reformulated = contextualize_chain.invoke({
                "chat_history": chat_history,
                "input": question
            })
        else:
            reformulated = question

        # Retrieve using the reformulated question
        docs = retriever.invoke(reformulated)
        return docs

    return retrieve_with_history


def _build_chain(llm: BaseChatModel | BaseLLM):
    """Build a conversational RAG chain using LCEL."""
    retriever = get_retriever()

    # Create history-aware retriever
    history_aware_retriever = _create_history_aware_retriever(llm, retriever)

    # Build chain components
    # 1. Retrieve documents (returns {docs, input, chat_history})
    retrieve_step = RunnableParallel({
        "context": history_aware_retriever,
        "input": itemgetter("input"),
        "chat_history": itemgetter("chat_history"),
    })

    # 2. Format context and generate answer
    def _prepare_inputs(inputs):
        """Prepare inputs for QA prompt."""
        docs = inputs["context"]
        return {
            "context": _format_docs(docs),
            "input": inputs["input"],
            "chat_history": inputs["chat_history"],
            "source_documents": docs,  # Pass through for later
        }

    # Complete chain
    rag_chain = (
        retrieve_step
        | RunnablePassthrough.assign(
            formatted_context=lambda x: _format_docs(x["context"]),
            source_documents=lambda x: x["context"]
        )
        | RunnablePassthrough.assign(
            answer=qa_prompt | llm | StrOutputParser()
        )
    )

    return rag_chain


# ── QA System Class ────────────────────────────────────────────────────

class QASystem:
    """
    High-level QA interface with automatic LLM fallback.

    Usage:
        qa = QASystem()
        result = qa.ask("What is Newton's second law?")
        print(result["answer"])
    """

    def __init__(self):
        self._primary_chain = None
        self._fallback_chain = None
        self._active_chain = None
        self._using_fallback = False
        self._chat_history = []  # Store chat history manually
        self._init_chains()

    def _init_chains(self):
        """Initialize primary and fallback chains."""
        # Primary
        try:
            llm = _resolve_primary_llm()
            self._primary_chain = _build_chain(llm)
            self._active_chain = self._primary_chain
            log.info("Primary QA chain ready (provider=%s)", PRIMARY_LLM)
        except Exception as e:
            log.error("Failed to init primary LLM (%s): %s", PRIMARY_LLM, e)
            self._primary_chain = None

        # Fallback
        try:
            fallback_llm = _resolve_fallback_llm()
            if fallback_llm:
                self._fallback_chain = _build_chain(fallback_llm)
                log.info("Fallback QA chain ready (HuggingFace)")
        except Exception as e:
            log.warning("Failed to init fallback LLM: %s", e)
            self._fallback_chain = None

        # If primary failed, use fallback from the start
        if self._active_chain is None and self._fallback_chain is not None:
            self._active_chain = self._fallback_chain
            self._using_fallback = True
            log.warning("Starting with fallback LLM")

        if self._active_chain is None:
            raise RuntimeError(
                "No LLM available. Set at least one of: "
                "GOOGLE_API_KEY, GITHUB_TOKEN, or HF_API_TOKEN in your .env"
            )

    def ask(self, question: str) -> dict:
        """
        Ask a question and return a dict with:
          - answer: str
          - source_documents: list[Document]
          - provider: str (which LLM answered)
        """
        # Try the active chain
        try:
            result = self._active_chain.invoke({
                "input": question,
                "chat_history": self._chat_history
            })

            answer = result.get("answer", "")
            source_docs = result.get("source_documents", [])

            # Update chat history (keep last 20 messages = 10 exchanges)
            self._chat_history.append(HumanMessage(content=question))
            self._chat_history.append(AIMessage(content=answer))
            if len(self._chat_history) > 20:
                self._chat_history = self._chat_history[-20:]

            provider = "fallback (HuggingFace)" if self._using_fallback else PRIMARY_LLM
            return {
                "answer": answer,
                "source_documents": source_docs,
                "provider": provider,
            }
        except Exception as primary_err:
            log.error("Active chain failed: %s", primary_err)

        # Attempt fallback
        if not self._using_fallback and self._fallback_chain is not None:
            log.warning("Switching to fallback LLM")
            self._using_fallback = True
            self._active_chain = self._fallback_chain
            try:
                result = self._fallback_chain.invoke({
                    "input": question,
                    "chat_history": self._chat_history
                })

                answer = result.get("answer", "")
                source_docs = result.get("source_documents", [])

                # Update chat history
                self._chat_history.append(HumanMessage(content=question))
                self._chat_history.append(AIMessage(content=answer))
                if len(self._chat_history) > 20:
                    self._chat_history = self._chat_history[-20:]

                return {
                    "answer": answer,
                    "source_documents": source_docs,
                    "provider": "fallback (HuggingFace)",
                }
            except Exception as fb_err:
                log.error("Fallback chain also failed: %s", fb_err)

        return {
            "answer": "Sorry, I'm unable to answer right now. All LLM providers are unavailable.",
            "source_documents": [],
            "provider": "none",
        }

    def reset_memory(self):
        """Clear chat history."""
        self._chat_history = []
        log.info("Chat memory cleared")
