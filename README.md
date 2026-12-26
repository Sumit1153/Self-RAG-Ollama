# Self-RAG using LangGraph and Ollama

## Overview

This project implements a Self-RAG (Self-Reflective Retrieval-Augmented Generation) system using LangGraph, LangChain, Ollama, and FAISS.

The system intelligently decides whether document retrieval is required, retrieves relevant information from PDF documents, generates answers, and verifies whether the generated answers are supported by the retrieved context.

The project runs locally using Ollama without requiring external LLM API keys.

## Architecture

```mermaid
flowchart TD
    Q[Question] --> D{Retrieval needed?}
    D -- no --> G0[Answer directly]
    D -- yes --> R[Retrieve] --> REL{Relevant chunks?}
    REL -- yes --> G[Generate] --> S{Fully supported?}
    S -- no --> V[Revise] --> S
    S -- yes --> U{Useful?}
    U -- yes --> A[Answer]
    U -- no --> W[Rewrite query] --> R
    REL -- no --> W
```

Revisions and query rewrites are each limited to 2. If no supported, useful answer is found, the app says so.

## Technologies Used

- Python
- LangChain
- LangGraph
- Ollama
- Llama 3.2
- nomic-embed-text
- FAISS
- Pydantic
- PyPDFLoader
- Jupyter Notebook

## Project Structure

| File | Purpose |
|---|---|
| `self_rag.py` | The LangGraph pipeline and command line |
| `app.py` | Streamlit web app |
| `evaluate.py` | 20 questions with known answers |
| `tests/` | Graph tests with a fake model |
| `self_rag.ipynb` | First notebook version |

## Local Setup

### 1. Install Ollama

Download Ollama:

https://ollama.com/

### 2. Download Models

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
```

### 3. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run

Start Ollama if it is not already running (`ollama serve`), then:

```bash
streamlit run app.py
python self_rag.py "What is the notice period?"
python evaluate.py
```

Tests: `pip install -r requirements-dev.txt` then `pytest -q`.

### Troubleshooting: CUDA error

If Ollama stops with a `CUDA error`, run the chat model on the CPU. It is slower.

```bash
# PowerShell
$env:OLLAMA_NUM_GPU = "0"

# macOS / Linux
export OLLAMA_NUM_GPU=0
```

## API Requirements

No external API key is required.

The project uses locally running Ollama models for:
- LLM inference
- Embedding generation
- Document relevance evaluation
- Answer verification

## Key Features

- Intelligent retrieval decision
- Context-based document retrieval
- Document relevance filtering
- Hallucination reduction through answer verification
- Automatic answer revision
- Local LLM execution
- No external API dependency

## Limitations and Future Improvements

- The same small model writes and checks answers, so the checks can be wrong.
- The index is rebuilt on every start.
- Next: hybrid search, document upload and conversation memory.

The PDFs contain fictional sample data.

## Author

Sumit Biswas
