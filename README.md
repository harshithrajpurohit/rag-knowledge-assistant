# Enterprise RAG Knowledge Assistant

A Streamlit chat assistant that answers questions strictly grounded in uploaded PDF and Markdown documents, returning inline citations ([source, p.page]) and an "I don't know based on the provided documents." fallback when information is not present.

## Architecture
1) Ingestion & Chunking (src/ingest.py): Extracts text from .pdf (via pymupdf with 1-indexed page metadata) and .md files into overlapping chunks (chunk_size=800, overlap=150).

2) Hybrid Retrieval & Re-ranking (src/retriever.py):
Dense search: chromadb + local sentence-transformers (all-MiniLM-L6-v2)
Sparse search: rank_bm25 (BM25Okapi)
Fusion: Reciprocal Rank Fusion (RRF, k=60)
Re-ranking: cross-encoder/ms-marco-MiniLM-L-6-v2

3) Grounded Generation (src/qa.py): Streams answers via Groq (openai/gpt-oss-120b, temperature=0.0) with inline citations.

4) UI (app.py): Streamlit sidebar for uploading/indexing documents and main chat interface with expandable source passages.

   
## Setup (Windows PowerShell)

1) Clone the repository and create a Python 3.12 virtual environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
2) Configure your Groq API key: Copy .env.example to .env and add your key:

```
text
GROQ_API_KEY=your_key_here
```

3) Run the Groq smoke test:

```
powershell
.\.venv\Scripts\python.exe -m scripts.test_groq
```
## Usage

Launch the Streamlit app:
```
powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```
Upload PDF or Markdown files in the sidebar, click Index Uploaded Files, and start asking questions.

## Evaluation

An end-to-end 50 Q&A evaluation suite (45 in-scope + 5 out-of-scope questions) is included in eval/qa_dataset.json:
```
powershell
.\.venv\Scripts\python.exe -m scripts.run_eval
```
Retrieval Hit Rate (in-scope): 1.00 (45/45) & Answer Keyword Match Accuracy: 0.82 (41/50, including 5/5 out-of-scope "I don't know" responses)
