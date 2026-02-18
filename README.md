# RAG Pipeline — Medical Documents Q&A

A Retrieval-Augmented Generation (RAG) system that answers questions strictly from **Cancer.pdf** and **Asthma.pdf**.

---

## Stack

| Component       | Choice                                   | Details                                      |
|-----------------|------------------------------------------|----------------------------------------------|
| **LLM**         | `meta/llama-3.1-70b-instruct`            | Via NVIDIA NIM free API                      |
| **Embeddings**  | `nvidia/nv-embedqa-e5-v5`               | Via NVIDIA NIM free API                      |
| **Framework**   | LangChain (LCEL)                         | `langchain`, `langchain-nvidia-ai-endpoints` |
| **Vector Store**| FAISS                                    | Saved to `./vector_store/` on disk           |
| **PDF Loader**  | `PyPDFLoader`                            | Text only, images ignored                    |

---

## Quick Start

### 1. Get a free NVIDIA NIM API key
Sign up at <https://build.nvidia.com/> → copy your API key.

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Set your API key
```bash
# Linux / macOS
export NVIDIA_API_KEY="nvapi-xxxxxxxxxxxx"

# Windows PowerShell
$env:NVIDIA_API_KEY="nvapi-xxxxxxxxxxxx"
```

### 4. Place the PDFs
Put `Cancer.pdf` and `Asthma.pdf` in the **same folder** as `Assignment.ipynb`.

### 5. Run the notebook
```bash
jupyter notebook Assignment.ipynb
```

Execute cells top-to-bottom. On first run the FAISS index is built and saved to `./vector_store/`. Subsequent runs load from disk automatically.

---

## Architecture

```
PDFs
 │
 ▼
PyPDFLoader  ──►  RecursiveCharacterTextSplitter  ──►  Chunks (800 tokens, 150 overlap)
                                                           │
                                                           ▼
                                              NVIDIAEmbeddings (nv-embedqa-e5-v5)
                                                           │
                                                           ▼
                                                   FAISS vector store
                                                   (saved to ./vector_store/)
                                                           │
                                         Question ─────►  Retriever (top-5)
                                                           │
                                                           ▼
                                              ChatNVIDIA (llama-3.1-70b-instruct)
                                                           │
                                                           ▼
                                                         Answer
```

---

## Files

```
rag_assignment/
├── Assignment.ipynb      # Main notebook
├── README.md             # This file
├── requirements.txt      # Python dependencies
├── Cancer.pdf            # Source document (add manually)
├── Asthma.pdf            # Source document (add manually)
└── vector_store/         # FAISS index files (auto-generated)
    ├── index.faiss
    └── index.pkl
```

---

## Notes

- The LLM is instructed to answer **only** from the retrieved context. If the answer isn't in the documents it will say so.
- Re-running the ingestion cell after adding/changing PDFs will automatically rebuild and save the vector store.
- Chunk size (800) and overlap (150) can be tuned in Cell 1 (`CHUNK_SIZE` / `CHUNK_OVERLAP`).
