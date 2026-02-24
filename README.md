# RAG-DPR-LegalQA

An end-to-end **Retrieval-Augmented Generation (RAG)** pipeline built in clean, well-documented Python.

This project demonstrates how to:

- Load and parse a PDF document
- Chunk text with overlap
- Embed passages using Facebook DPR models
- Store embeddings in a FAISS vector index
- Retrieve and rerank relevant passages
- Generate grounded answers using Mistral-7B-Instruct

Designed for legal-style document question answering where answers must come strictly from the provided document.

---

## 🚀 Overview

This repository implements a simple but complete RAG pipeline:

1. **Load PDF** → Extract full document text  
2. **Chunk Text** → Fixed-size chunks with overlap  
3. **Embed Passages** → DPR context encoder  
4. **Index with FAISS** → Fast vector similarity search  
5. **Retrieve Candidates** → DPR question encoder  
6. **Rerank Results** → Cross-encoder (MS MARCO MiniLM)  
7. **Build Prompt** → Query + top passages  
8. **Generate Answer** → Mistral-7B-Instruct  

The model is instructed to answer **strictly using retrieved context** and respond with `"I don't know"` if the answer is not present.

---

## 🧠 Architecture

User Query
↓
DPR Question Encoder
↓
FAISS Vector Search
↓
Top-K Passages
↓
Cross-Encoder Reranker
↓
Top-N Context
↓
Prompt Construction
↓
Mistral-7B-Instruct
↓
Final Answer

---

## 📦 Requirements

Install dependencies:

```
pip install torch transformers sentence-transformers faiss-cpu pypdf
```

If using GPU:
```
pip install faiss-gpu
```

# 📁 Project Structure

```
.
├── RAG_DPR_RR.py
├── constitution.pdf   # Your source document
└── README.md
```

# ⚙️ How It Works

## 1️⃣ Load PDF
The script reads a PDF file (`constitution.pdf`) and extracts all text using `pypdf`.

## 2️⃣ Chunking
Text is split into fixed-length chunks (default 400 characters) with overlap (default 50 characters) to avoid cutting off relevant context between chunks.

## 3️⃣ Embedding
- Passage embeddings: `facebook-dpr-ctx_encoder-single-nq-base`
- Query embeddings: `facebook-dpr-question_encoder-single-nq-base`

## 4️⃣ Vector Index
Embeddings are stored in a FAISS `IndexFlatIP` index for inner-product similarity search.

## 5️⃣ Retrieval
Top-K similar chunks are retrieved based on query embedding similarity.

## 6️⃣ Reranking
A cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) reranks retrieved passages for improved relevance.

## 7️⃣ Generation
`mistralai/Mistral-7B-Instruct-v0.1` generates the final answer using:

- Low temperature (0.2)
- Top-p sampling (0.9)
- Max 300 new tokens

---

# ▶️ Usage

Place your PDF file in the project root:

```
constitution.pdf
```

Run:

```
python RAG_DPR_RR.py
```

Example query inside the script:

```python
response = rag_pipeline("What does Article 21 protect?")
print(response)
```

---

# 🛡 Design Philosophy

- Minimal and readable
- Fully commented
- Modular functions
- Clear RAG stages
- Strict context grounding

This implementation prioritizes clarity over abstraction, making it ideal for learning, experimentation, and extension into production systems.

---

# 📚 Models Used

- **DPR Question Encoder** – Query embeddings  
- **DPR Context Encoder** – Passage embeddings  
- **MS MARCO Cross-Encoder MiniLM** – Reranking  
- **Mistral-7B-Instruct** – Final answer generation  

---

# 🔧 Customization Ideas

- Swap FAISS index type (HNSW, IVF)
- Add metadata filtering
- Use sentence-based chunking
- Integrate streaming generation
- Deploy as a FastAPI service
- Add evaluation metrics (Recall@K, MRR)

---

# ⚠️ Notes

- Mistral-7B requires significant memory (~14–16GB GPU recommended).
- CPU-only execution will be slow.
- Ensure your PDF text extraction works properly (scanned PDFs require OCR).

---

# 📜 License

MIT License (or choose your preferred license).

---

# ✨ Future Improvements

- Hybrid sparse + dense retrieval
- Multi-document support
- Conversation memory
- Automatic citation formatting
- Quantized model loading for lower memory use

---

If you found this helpful, consider ⭐ starring the repo!
