"""
Edutech QA — Streamlit Chat Interface

A clean chat UI for the academic Q&A system with:
  - Chat-style conversation
  - Response time display
  - Retrieved context toggle
  - Provider indicator
  - Session memory with reset button
"""

import time
import streamlit as st

# ── Page Config ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Edutech QA",
    page_icon="📚",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ── Sidebar ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📚 Edutech QA")
    st.markdown("**AI-powered academic Q&A**")
    st.markdown("---")
    st.markdown(
        "Subjects: Physics, Mathematics, Chemistry, Computer Science"
    )

    show_context = st.checkbox("Show retrieved context", value=False)
    show_provider = st.checkbox("Show LLM provider", value=True)

    st.markdown("---")
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        if "qa_system" in st.session_state:
            st.session_state.qa_system.reset_memory()
        st.rerun()

    st.markdown("---")
    st.caption("Built with LangChain + FAISS + Streamlit")


# ── Initialize QA system (cached) ──────────────────────────────────────
@st.cache_resource(show_spinner="Loading knowledge base and models...")
def load_qa_system():
    from src.qa_chain import QASystem
    return QASystem()


try:
    qa_system = load_qa_system()
    st.session_state.qa_system = qa_system
except Exception as e:
    st.error(
        f"**Failed to initialize QA system.**\n\n"
        f"Check your `.env` file has valid API keys.\n\n"
        f"Error: `{e}`"
    )
    st.stop()

# ── Chat History ────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display existing messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        if msg["role"] == "assistant":
            meta = msg.get("meta", {})
            cols = st.columns(3)
            if meta.get("time_ms"):
                cols[0].caption(f"⏱️ {meta['time_ms']} ms")
            if show_provider and meta.get("provider"):
                cols[1].caption(f"🤖 {meta['provider']}")

            if show_context and meta.get("sources"):
                with st.expander("📄 Retrieved Context"):
                    for i, src in enumerate(meta["sources"], 1):
                        st.markdown(
                            f"**{i}. [{src['subject']}]** {src['question']}\n\n"
                            f"> {src['answer']}"
                        )

# ── User Input ──────────────────────────────────────────────────────────
if prompt := st.chat_input("Ask an academic question..."):
    # Display user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate answer
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            start = time.perf_counter()
            result = qa_system.ask(prompt)
            elapsed_ms = round((time.perf_counter() - start) * 1000)

        answer = result["answer"]
        provider = result.get("provider", "unknown")
        sources = [
            {
                "subject": doc.metadata.get("subject", ""),
                "question": doc.metadata.get("question", ""),
                "answer": doc.metadata.get("answer", ""),
            }
            for doc in result.get("source_documents", [])
        ]

        st.markdown(answer)

        cols = st.columns(3)
        cols[0].caption(f"⏱️ {elapsed_ms} ms")
        if show_provider:
            cols[1].caption(f"🤖 {provider}")

        if show_context and sources:
            with st.expander("📄 Retrieved Context"):
                for i, src in enumerate(sources, 1):
                    st.markdown(
                        f"**{i}. [{src['subject']}]** {src['question']}\n\n"
                        f"> {src['answer']}"
                    )

        # Save to history
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "meta": {
                    "time_ms": elapsed_ms,
                    "provider": provider,
                    "sources": sources,
                },
            }
        )
