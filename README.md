# DocuChat

A simple PDF Question-Answering Assistant built with Python, Streamlit, Sentence-Transformers, and FAISS.

## Features
- Upload any multi-page PDF document
- Automatic text extraction and overlapping chunking
- Local vector indexing with `FAISS` and `Sentence-Transformers` (`all-MiniLM-L6-v2`)
- Context-grounded Q&A interface via Streamlit

## Tech Stack
- Python, Streamlit, PyPDF2, Sentence-Transformers, FAISS

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
