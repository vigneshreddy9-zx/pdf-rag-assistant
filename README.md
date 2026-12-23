# PDF RAG Assistant

A small Retrieval-Augmented Generation (RAG) application that lets users upload PDF documents and ask questions about their contents. It retrieves relevant passages with semantic search and uses Google's Gemini model to generate answers grounded in those passages.

## Features

- Upload multiple PDF files.
- Extract text and split it into overlapping chunks.
- Create semantic embeddings with `all-MiniLM-L6-v2`.
- Retrieve relevant chunks using FAISS similarity search.
- Generate context-grounded answers with Gemini.
- Display retrieved passages, source filenames, page numbers and similarity scores.
- Keep a chat history during the current Streamlit session.

## Tech stack

- Python and Streamlit
- Google Gemini API (`google-genai`)
- Sentence Transformers
- FAISS
- PyPDF

## How RAG works in this project

1. **Ingestion:** PyPDF extracts text from each uploaded PDF page.
2. **Chunking:** Page text is split into smaller overlapping chunks.
3. **Embedding:** Sentence Transformers converts each chunk into a vector.
4. **Indexing:** FAISS stores vectors for similarity search.
5. **Retrieval:** The user's question is embedded and the most similar chunks are selected.
6. **Generation:** Gemini receives the question and retrieved context and generates an answer. The prompt instructs it to stay within the supplied context and cite source pages.

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
cd YOUR_REPOSITORY
```

### 2. Create and activate a virtual environment

Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add your Gemini API key

Copy `.env.example` to `.env` and add your key:

```env
GOOGLE_API_KEY=your_actual_api_key
```

Get an API key from [Google AI Studio](https://aistudio.google.com/).

**Never commit `.env` or share your API key.** The `.gitignore` file excludes it.

### 5. Start the app

```bash
streamlit run app.py
```

The app opens in your browser. Upload PDFs and ask questions.

## Limitations

- Text-based PDFs work best. Scanned/image-only PDFs need OCR, which is not included.
- The FAISS index is created in memory when PDFs are uploaded; it is not persisted.
- The app uses a fixed Gemini model name in the source. Check current model availability and your API access if generation fails.
- Similarity scores are retrieval signals, not proof that an answer is correct.
- Do not upload confidential documents to an external API unless you are authorized to do so.

## Ideas for further improvement

- Add OCR for scanned PDFs.
- Persist indexes and support document collections.
- Add automated retrieval and answer-quality evaluation.
- Add filters by filename and page.
- Add streaming responses and richer chat history.

## Project description

An LLM-powered PDF assistant that uses RAG, semantic search and Gemini to answer questions from uploaded documents with source-page references.
