"""
Ingest PDF papers into ChromaDB vector store.
Run this once after adding PDFs to the papers/ directory.

Usage: python ingest.py
"""

import os
import hashlib
import pdfplumber
import chromadb
from sentence_transformers import SentenceTransformer

PAPERS_DIR = "papers"
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "ethical_ai_docs"
CHUNK_SIZE = 400   # words per chunk
CHUNK_OVERLAP = 60 # overlapping words between chunks
EMBED_MODEL = "all-MiniLM-L6-v2"


def load_pdf(path: str) -> str:
    text_parts = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
    return "\n".join(text_parts)


def chunk_text(text: str) -> list[str]:
    words = text.split()
    chunks = []
    step = CHUNK_SIZE - CHUNK_OVERLAP
    for i in range(0, len(words), step):
        chunk = " ".join(words[i : i + CHUNK_SIZE])
        if len(chunk.strip()) > 50:  # skip tiny trailing chunks
            chunks.append(chunk)
    return chunks


def ingest():
    pdf_files = [f for f in os.listdir(PAPERS_DIR) if f.lower().endswith(".pdf")]

    if not pdf_files:
        print(f"No PDFs found in '{PAPERS_DIR}/' — add your papers there first.")
        return

    print(f"Found {len(pdf_files)} PDF(s): {', '.join(pdf_files)}")

    # Load embedding model
    print(f"\nLoading embedding model '{EMBED_MODEL}'...")
    model = SentenceTransformer(EMBED_MODEL)

    # Set up ChromaDB (persistent)
    db = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        db.delete_collection(COLLECTION_NAME)
        print("Cleared existing collection.")
    except Exception:
        pass
    collection = db.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    all_texts: list[str] = []
    all_ids: list[str] = []
    all_meta: list[dict] = []

    for pdf_file in pdf_files:
        path = os.path.join(PAPERS_DIR, pdf_file)
        print(f"\nProcessing '{pdf_file}'...")
        text = load_pdf(path)
        chunks = chunk_text(text)
        print(f"  → {len(chunks)} chunks")

        for i, chunk in enumerate(chunks):
            uid = hashlib.md5(f"{pdf_file}::{i}".encode()).hexdigest()
            all_texts.append(chunk)
            all_ids.append(uid)
            all_meta.append({"source": pdf_file, "chunk_index": i})

    # Embed all chunks
    print(f"\nEmbedding {len(all_texts)} chunks (this may take a minute)...")
    embeddings = model.encode(all_texts, show_progress_bar=True, batch_size=32)

    # Store in ChromaDB in batches of 500
    batch = 500
    for start in range(0, len(all_texts), batch):
        collection.add(
            documents=all_texts[start : start + batch],
            embeddings=embeddings[start : start + batch].tolist(),
            ids=all_ids[start : start + batch],
            metadatas=all_meta[start : start + batch],
        )

    print(f"\nDone. Stored {len(all_texts)} chunks from {len(pdf_files)} papers.")
    print("Run 'chainlit run app.py' to start the chatbot.")


if __name__ == "__main__":
    ingest()
