# Self-RAG using LangGraph and Ollama

## Overview

This project implements a Self-RAG (Self-Reflective Retrieval-Augmented Generation) system using LangGraph, LangChain, Ollama, and FAISS.

The system intelligently decides whether document retrieval is required, retrieves relevant information from PDF documents, generates answers, and verifies whether the generated answers are supported by the retrieved context.

The project runs locally using Ollama without requiring external LLM API keys.

## Architecture

1. **Document Ingestion:** Loads external PDF documents using PyPDFLoader.
2. **Text Splitting:** Splits documents into chunks using RecursiveCharacterTextSplitter.
3. **Embedding Generation:** Generates embeddings using Ollama's nomic-embed-text model.
4. **Vector Storage:** Stores document embeddings using FAISS.
5. **Retrieval Decision:** LangGraph decides whether retrieval is necessary.
6. **Document Retrieval:** Retrieves relevant document chunks.
7. **Relevance Checking:** Evaluates retrieved documents using structured output.
8. **Answer Generation:** Generates answers using retrieved context.
9. **Answer Verification:** Checks whether generated answers are fully supported by the context.
10. **Answer Revision:** Revises unsupported answers and verifies them again.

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

```text
Self-RAG-Ollama/
│
├── self_rag.ipynb
├── pdf1.pdf
├── pdf2.pdf
├── pdf3.pdf
├── .gitignore
└── README.md
```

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
pip install langchain langchain-community langchain-core langchain-ollama langchain-text-splitters langgraph faiss-cpu pypdf pydantic python-dotenv jupyter
```

### 4. Run Ollama

```bash
ollama serve
```

### 5. Run the Project

Open the notebook:

```bash
jupyter notebook self_rag.ipynb
```

Execute the notebook cells.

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

## Future Improvements

- Add Streamlit user interface
- Add conversation memory
- Improve retrieval with hybrid search
- Add document upload functionality
- Add evaluation metrics

## Author

Sumit Biswas
