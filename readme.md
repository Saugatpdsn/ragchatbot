# Gemini RAG Chatbot

A basic **Retrieval-Augmented Generation (RAG)** chatbot that allows users to ask questions about information contained in a PDF document.

The project uses **LangChain**, **Google Gemini**, **Gemini Embeddings**, and **ChromaDB**.

## Architecture

```text
                PDF Document
                     │
                     ▼
              PyPDFLoader
                     │
                     ▼
              Text Chunking
                     │
                     ▼
        Gemini Embedding Model
                     │
                     ▼
                ChromaDB
                     │
                     │
                     ▼
User Question ──► Query Embedding
                     │
                     ▼
             Similarity Search
                     │
                     ▼
             Relevant Chunks
                     │
                     ▼
              Gemini LLM
                     │
                     ▼
                 Answer