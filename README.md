# 🤖 Personal RAG Document Assistant

> Chat with your own documents using AI. Ask questions in natural language — get answers grounded in your documents with source citations.

## 📸 Demo
![RAG Assistant Demo](screenshot.png)

## ✨ What it does
- 📄 Upload PDFs and text files into `docs/` folder
- 💬 Ask questions in natural language
- 🔍 Get answers with source citations showing which document answered
- 🧠 Conversation memory across follow-up questions
- 💰 100% free — no paid APIs needed

## 🛠️ Tech Stack
| Tool | Purpose |
|------|---------|
| LangChain | Orchestration framework |
| ChromaDB | Local vector database |
| HuggingFace (all-MiniLM-L6-v2) | Sentence embeddings |
| Groq API (Llama 3.3) | Free LLM inference |
| Streamlit | Web interface |

## 🧠 How RAG works
1. Documents are split into chunks (1000 chars, 200 overlap)
2. Each chunk is converted to a vector using HuggingFace embeddings
3. Vectors are stored locally in ChromaDB
4. User question is embedded using the same model
5. Top 4 relevant chunks retrieved by similarity search
6. LLM answers using **only** retrieved context — no hallucination

## 🚀 Setup

### 1. Install dependencies
pip install langchain langchain-groq langchain-community langchain-text-splitters chromadb sentence-transformers streamlit pypdf

### 2. Get free Groq API key
Sign up at console.groq.com — it's free

### 3. Set API key
$env:GROQ_API_KEY="your_key_here"

### 4. Add your documents
Copy any PDF or text file into the docs/ folder

### 5. Run
streamlit run app.py

## 📁 Project Structure
Personal-RAG-Document-Assistant/
├── docs/       ← add your PDFs here
├── rag.py      ← terminal version
├── app.py      ← web UI version
└── README.md

## 💡 Why I built this
LLMs hallucinate when they don't know something. RAG solves this by 
retrieving relevant context from your own documents before answering. 
I built this to understand RAG end-to-end and create a practical tool 
for studying from personal notes and PDFs.
