# Enterprise RAG Knowledge Assistant (Student Edition)

A Streamlit chat assistant that answers questions strictly grounded in uploaded PDF and Markdown documents, returning citations (file name, page, and passage).

## Setup (Windows PowerShell)

1. Create and populate the virtual environment using Python 3.12:
   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. Create a `.env` file from `.env.example` and add your Groq API key:
   ```text
   GROQ_API_KEY=your_key_here
   ```

## Smoke Test & Run

Verify Groq API connectivity:
```powershell
.\.venv\Scripts\python.exe -m scripts.test_groq
```

Launch the Streamlit app:
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```
