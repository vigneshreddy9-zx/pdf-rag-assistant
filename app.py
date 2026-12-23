import os
from typing import List, Dict

import streamlit as st
from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

load_dotenv()

st.set_page_config(page_title="PDF RAG Assistant", page_icon="📚", layout="wide")

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def extract_pdf_pages(uploaded_files) -> List[Dict]:
    documents = []
    for uploaded_file in uploaded_files:
        reader = PdfReader(uploaded_file)
        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                documents.append({
                    "text": text.strip(),
                    "source": uploaded_file.name,
                    "page": page_number,
                })
    return documents

def chunk_documents(documents: List[Dict], chunk_size: int = 900, overlap: int = 150):
    chunks = []
    for doc in documents:
        text = doc["text"]
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk = text[start:end].strip()
            if chunk:
                chunks.append({
                    "text": chunk,
                    "source": doc["source"],
                    "page": doc["page"],
                })
            if end == len(text):
                break
            start = max(0, end - overlap)
    return chunks

def build_index(chunks, model):
    texts = [chunk["text"] for chunk in chunks]
    vectors = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    vectors = np.asarray(vectors, dtype="float32")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index

def retrieve(question, chunks, index, model, top_k=4):
    query_vector = model.encode([question], convert_to_numpy=True, normalize_embeddings=True)
    query_vector = np.asarray(query_vector, dtype="float32")
    scores, indices = index.search(query_vector, min(top_k, len(chunks)))
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx >= 0:
            item = dict(chunks[int(idx)])
            item["score"] = float(score)
            results.append(item)
    return results

def answer_question(question, contexts, api_key):
    client = genai.Client(api_key=api_key)
    context_text = "\n\n".join(
        f"[Source: {item['source']}, page {item['page']}]\n{item['text']}"
        for item in contexts
    )
    prompt = f"""You are a helpful assistant answering questions about uploaded documents.
Use ONLY the context below. If the answer is not present, say:
"I couldn't find that information in the uploaded documents."
Do not invent facts. Cite the source filename and page number for factual claims.

CONTEXT:
{context_text}

QUESTION:
{question}

Give a clear, concise answer with source citations."""
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )
    return response.text or "The model returned an empty response."

st.title("📚 Chat with your PDFs")
st.caption("A beginner-friendly Retrieval-Augmented Generation (RAG) app using Gemini, sentence-transformers and FAISS.")

api_key = os.getenv("GOOGLE_API_KEY", "")
with st.sidebar:
    st.header("Setup")
    if not api_key:
        api_key = st.text_input("Google Gemini API key", type="password")
    st.markdown("**How it works**")
    st.write("PDF → text extraction → chunks → embeddings → FAISS retrieval → Gemini answer")
    st.caption("Your API key is used only by this app session. Do not commit it to GitHub.")

uploaded_files = st.file_uploader(
    "Upload one or more PDF files",
    type=["pdf"],
    accept_multiple_files=True,
)

if uploaded_files:
    with st.spinner("Reading PDFs and preparing the search index..."):
        pages = extract_pdf_pages(uploaded_files)
        chunks = chunk_documents(pages)
        embedding_model = load_embedding_model()
        index = build_index(chunks, embedding_model)
    st.success(f"Indexed {len(uploaded_files)} PDF(s) into {len(chunks)} searchable text chunks.")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Ask a question about your uploaded PDFs")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            if not api_key:
                st.error("Add your Google Gemini API key in the sidebar or set GOOGLE_API_KEY in a .env file.")
            else:
                try:
                    with st.spinner("Searching documents and generating an answer..."):
                        retrieved = retrieve(question, chunks, index, embedding_model)
                        response = answer_question(question, retrieved, api_key)
                    st.markdown(response)
                    with st.expander("Retrieved source passages"):
                        for item in retrieved:
                            st.markdown(
                                f"**{item['source']} — page {item['page']}** "
                                f"(similarity: {item['score']:.3f})"
                            )
                            st.write(item["text"])
                    st.session_state.messages.append({"role": "assistant", "content": response})
                except Exception as exc:
                    st.error(f"Something went wrong: {exc}")
else:
    st.info("Upload PDF files to begin. Scanned PDFs may need OCR before their text can be searched.")
