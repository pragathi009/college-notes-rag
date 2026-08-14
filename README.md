# 🎓 College Notes RAG Assistant

Upload college notes as a PDF and ask questions about the material.

## Setup

```bash
python -m venv venv
```

Windows PowerShell:
```powershell
venv\Scripts\Activate.ps1
```

Install:
```bash
pip install -r requirements.txt
```

Rename `.env.example` to `.env` and add:
```text
GOOGLE_API_KEY=your_key_here
```

Run:
```bash
streamlit run app.py
```

## Architecture

PDF → chunking → HuggingFace embeddings → FAISS → relevant chunks → Gemini → answer + source pages

## Example questions

- Explain normalization in DBMS.
- What is overfitting?
- Explain supervised vs unsupervised learning.
- What are the advantages of indexing?
- Explain PCA in simple words.
