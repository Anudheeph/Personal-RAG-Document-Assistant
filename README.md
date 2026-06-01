# Personal RAG Document Assistant

Chat with your own documents using AI. Ask questions in natural language and get answers grounded in your documents with source citations.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![LangChain](https://img.shields.io/badge/LangChain-latest-green)
![Streamlit](https://img.shields.io/badge/Streamlit-latest-red)
![Cost](https://img.shields.io/badge/Cost-$0-brightgreen)

## What it does
- Upload PDFs and text files
- Ask questions in natural language
- Get answers with source citations
- Conversation memory across follow-up questions
- 100% free — no paid APIs needed

## Tech Stack
- **LangChain** — orchestration framework
- **ChromaDB** — local vector database
- **HuggingFace** — sentence embeddings (all-MiniLM-L6-v2)
- **Groq API** — free LLM inference (Llama 3.3)
- **Streamlit** — web interface

## How RAG works
1. Documents split into chunks (1000 chars, 200 overlap)
2. Chunks converted to vectors using HuggingFace embeddings
3. Vectors stored locally in ChromaDB
4. User question embedded using same model
5. Top 4 relevant chunks retrieved by similarity search
6. LLM answers using only retrieved context — no hallucination

## Setup
```bash
pip install langchain langchain-groq langchain-community langchain-text-splitters chromadb sentence-transformers streamlit pypdf
```

Set your free Groq API key from console.groq.com:
```bash
$env:GROQ_API_KEY="your_key_here"
```

Add your PDFs to the `docs/` folder, then run:
```bash
streamlit run app.py
```
