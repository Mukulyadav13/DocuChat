import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np


@st.cache_resource
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")


def extract_chunks(pdf_file, chunk_size=500, overlap=80):
    reader = PdfReader(pdf_file)
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def build_index(chunks, model):
    embeddings = model.encode(chunks, convert_to_numpy=True).astype("float32")
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    return index


st.set_page_config(page_title="DocuChat - PDF Q&A", layout="centered")
st.title("DocuChat: PDF Question-Answering Assistant")

uploaded = st.file_uploader("Upload a PDF document", type=["pdf"])
if uploaded:
    model = load_embedder()
    chunks = extract_chunks(uploaded)
    if not chunks:
        st.warning("Could not extract readable text from this PDF.")
    else:
        index = build_index(chunks, model)
        st.success(f"Indexed {len(chunks)} text chunks.")
        query = st.text_input("Ask a question about the document:")
        if query:
            q_vec = model.encode([query], convert_to_numpy=True).astype("float32")
            _, indices = index.search(q_vec, k=min(3, len(chunks)))
            st.subheader("Most Relevant Passages")
            for rank, idx in enumerate(indices[0], start=1):
                st.markdown(f"**Match {rank}:**")
                st.write(chunks[idx])
