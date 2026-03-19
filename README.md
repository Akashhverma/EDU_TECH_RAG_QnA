# Edutech QA — AI-Powered Academic Question & Answer System

A production-grade conversational AI system that answers academic questions across **Physics, Mathematics, Chemistry, and Computer Science** using Retrieval-Augmented Generation (RAG).

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Streamlit Chat UI                        │
│               (app.py — chat interface)                     │
├─────────────────────────────────────────────────────────────┤
│                   QA Chain (src/qa_chain.py)                │
│        ConversationalRetrievalChain + Memory Buffer         │
│          + Custom Prompt Engineering + Fallback             │
├──────────────┬──────────────────────┬───────────────────────┤
│  Retriever   │      LLM Layer       │    Chat Memory        │
│  (FAISS)     │  ┌────────────────┐  │  ConversationBuffer   │
│  top-k=4     │  │ Primary:       │  │  WindowMemory (k=5)   │
│              │  │  Gemini /      │  │                       │
│              │  │  GitHub Models │  │                       │
│              │  ├────────────────┤  │                       │
│              │  │ Fallback:      │  │                       │
│              │  │  HuggingFace   │  │                       │
│              │  └────────────────┘  │                       │
├──────────────┴──────────────────────┴───────────────────────┤
│              Vector Store (FAISS Index)                      │
│         Sentence Transformers (all-MiniLM-L6-v2)            │
├─────────────────────────────────────────────────────────────┤
│              Data Layer (120 Q&A pairs)                      │
│    Physics · Math · Chemistry · Computer Science            │
└─────────────────────────────────────────────────────────────┘
```

## Folder Structure

```
Edutech_QA/
├── app.py                  # Streamlit chat UI
├── config/
│   ├── __init__.py
│   └── settings.py         # Centralized configuration
├── src/
│   ├── __init__.py
│   ├── data_loader.py      # JSON loading & preprocessing
│   ├── embeddings.py       # Sentence Transformer embeddings
│   ├── vector_store.py     # FAISS index build/load/save
│   ├── retriever.py        # Semantic retrieval wrapper
│   ├── llm_primary.py      # Google Gemini LLM
│   ├── llm_github.py       # GitHub Copilot / Models LLM
│   ├── llm_fallback.py     # HuggingFace fallback LLM
│   ├── qa_chain.py         # Orchestration + fallback logic
│   ├── evaluation.py       # Retrieval accuracy evaluator
│   └── logger.py           # Logging utility
├── data/
│   └── dataset.json        # 120 Q&A pairs (4 subjects)
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── .gitignore
└── README.md
```

## Quick Start

### 1. Clone & enter the project

```bash
cd Edutech_QA
```

### 2. Create a virtual environment

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API keys

```bash
cp .env.example .env
```

Edit `.env` and add **at least one** API key:

| Provider | Variable | How to get it |
|----------|----------|---------------|
| Google Gemini (recommended) | `GOOGLE_API_KEY` | [Google AI Studio](https://aistudio.google.com/apikey) |
| GitHub Copilot / Models | `GITHUB_TOKEN` | [GitHub Tokens](https://github.com/settings/tokens) — classic token |
| HuggingFace (fallback) | `HF_API_TOKEN` | [HuggingFace Tokens](https://huggingface.co/settings/tokens) |

Set `PRIMARY_LLM` in `.env` to choose the primary:
- `gemini` — Google Gemini (default, fast, free tier available)
- `github` — GitHub Models via your Copilot token
- `huggingface` — HuggingFace Inference API

### 5. Run the app

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

## Using GitHub Copilot as the LLM

If you have a GitHub Copilot subscription and a classic personal access token:

1. Go to https://github.com/settings/tokens
2. Generate a **classic** token with the `copilot` scope
3. In `.env`:
   ```
   PRIMARY_LLM=github
   GITHUB_TOKEN=ghp_your_token_here
   GITHUB_MODEL=gpt-4o-mini
   ```
4. This uses the **GitHub Models** inference endpoint, which provides access to GPT-4o, GPT-4o-mini, Llama, Mistral, Phi, and other models through your GitHub token.

Available models via GitHub Models (use model name without provider prefix):
- `gpt-4o-mini` (fast, cheap, recommended)
- `gpt-4o` (most capable)
- `Llama-3.2-11B-Vision-Instruct`
- `Mistral-small`
- `Phi-4`

## How the Fallback Works

```
User question
     │
     ▼
┌─ Primary LLM (Gemini / GitHub) ─┐
│   Try to generate answer          │
│   Success? → Return answer        │
│   Failure? ↓                      │
├──────────────────────────────────┤
│   Fallback LLM (HuggingFace)     │
│   Try to generate answer          │
│   Success? → Return answer        │
│   Failure? → Return error message │
└──────────────────────────────────┘
```

## Run Evaluation

Test retrieval accuracy on the built-in dataset:

```bash
python -m src.evaluation
```

This produces `data/eval_report.json` with hit rate, MRR, and per-query results.

## Docker Deployment

```bash
# Build and run
docker-compose up --build

# Or without compose
docker build -t edutech-qa .
docker run -p 8501:8501 --env-file .env edutech-qa
```

## Performance Optimizations

- **Embedding caching**: Model downloaded once, reused via singleton pattern
- **FAISS persistence**: Index built once and saved to disk; subsequent runs load instantly
- **Batch encoding**: Documents embedded in batches of 64
- **Normalized embeddings**: Cosine similarity via inner product (faster)
- **Streamlit caching**: `@st.cache_resource` prevents re-initialization on reruns
- **Conversation window**: Memory limited to last 5 exchanges to keep context focused

## Future Improvements

- Add PDF/textbook ingestion pipeline for custom knowledge bases
- Implement FastAPI backend for multi-client scaling
- Add user authentication and session management
- Support streaming responses for real-time answer generation
- Add support for image-based questions (diagrams, equations)
- Implement answer quality scoring with LLM-as-judge
- Add subject-specific prompt templates for better domain answers
- Integrate with learning management systems (LMS)
