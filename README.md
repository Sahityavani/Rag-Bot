# 📚 RAG-Based PDF Q&A Chatbot

## 📌 Project Description
This project is a Retrieval-Augmented Generation (RAG) chatbot that allows users to ask questions from multiple documents (PDF/TXT). It retrieves relevant context using FAISS vector search and generates accurate answers based on document content.

---

## 🚀 Features
- Multi-document support (PDF + TXT)
- Fast similarity search using FAISS
- Chunk-based document processing
- Context-based question answering
- Handles irrelevant questions safely (“Answer not found”)
- Shows source file and page number

---

## 🛠️ Tech Stack
- Python 3.10+
- LangChain
- FAISS (Vector Database)
- HuggingFace Embeddings (all-MiniLM-L6-v2)
- PyPDF
- NumPy

---

## 🏗️ Architecture Overview

1. Load documents from `/data`
2. Split documents into chunks
3. Convert chunks into embeddings
4. Store embeddings in FAISS vector database
5. User query → similarity search
6. Retrieve relevant chunks
7. Return answer + citation

---

## ✂️ Chunking Strategy
We used **RecursiveCharacterTextSplitter** with:
- Chunk size: 500
- Overlap: 100

Reason:
- Maintains context between chunks
- Improves retrieval accuracy
- Prevents information loss

---

## 🧠 Embedding Model & Vector DB

### Embedding Model:
- all-MiniLM-L6-v2 (HuggingFace)
- Lightweight and fast
- Good semantic understanding

### Vector Database:
- FAISS
- Chosen for:
  - Fast similarity search
  - Lightweight local storage
  - Easy integration with LangChain

---

## ⚙️ Setup Instructions

### 1. Clone repository
```bash
git clone <your-repo-url>
cd rag_bot