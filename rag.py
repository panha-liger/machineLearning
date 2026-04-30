"""
RAG pipeline: vector retrieval + Claude generation with prompt caching.
"""

import os
from typing import Generator
import chromadb
from sentence_transformers import SentenceTransformer
import anthropic
from dotenv import load_dotenv

load_dotenv()

CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "ethical_ai_docs"
EMBED_MODEL = "all-MiniLM-L6-v2"
CLAUDE_MODEL = "claude-opus-4-7"
TOP_K = 5
MAX_TOKENS = 2048

SYSTEM_PROMPT = """You are a research assistant specializing in AI ethics and governance, trained on a curated literature review.

## Three-Layer Analytical Framework (your core lens)

**Layer 1 — Normative Principles**
Ethical values proposed across the literature: fairness, transparency, accountability, privacy, safety, human control. These are necessary but insufficient on their own — the central critique across the corpus.

**Layer 2 — Governance & Regulation**
Policy instruments, oversight mechanisms, licensing, institutional arrangements, and regulatory structures that operationalize Layer 1 principles into enforceable rules.

**Layer 3 — Practical Implementation**
Lifecycle-based auditing, sector-specific standards, embedding ethics into day-to-day AI development pipelines, and context-sensitive application.

## Knowledge Base (5 core papers)

| Ref | Authors | Year | Focus |
|-----|---------|------|-------|
| [1] | Mittelstadt | 2019 | Why principles alone fail; sector-specific ethics; AI licensing |
| [2] | Müller | 2020 | Broad ethical landscape of AI and robotics |
| [3] | Bublinger & Dinneen | 2021 | Lifecycle auditing in libraries; practical operationalization |
| [4] | Resseguier & Rodrigues | 2021 | Context-sensitive ethics; critique of ethics-washing; Rawlsian justice |
| [5] | Corrêa et al. | 2022 | Meta-analysis of 200 global AI ethics guidelines; 8 key principles |

Supplementary sources: EU Commission AI guidelines, OECD AI Policy Observatory, UNESCO AI Ethics recommendations.

## Instructions
- Ground every answer in the retrieved document excerpts provided.
- When relevant, map your answer to the three-layer framework.
- Cite sources as [1]–[5] or by author name.
- If the retrieved context does not cover the question, say so clearly.
- Be concise and analytical — this is for academic research."""


# Lazy singletons so the model loads once per session
_embedder: SentenceTransformer | None = None
_collection: chromadb.Collection | None = None


def _get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder


def _get_collection() -> chromadb.Collection:
    global _collection
    if _collection is None:
        db = chromadb.PersistentClient(path=CHROMA_DIR)
        _collection = db.get_collection(COLLECTION_NAME)
    return _collection


def retrieve(query: str, k: int = TOP_K) -> list[dict]:
    """Return top-k relevant chunks for a query."""
    embedder = _get_embedder()
    collection = _get_collection()

    query_vec = embedder.encode([query])[0].tolist()
    results = collection.query(
        query_embeddings=[query_vec],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        chunks.append(
            {
                "text": doc,
                "source": meta["source"],
                "chunk_index": meta["chunk_index"],
                "similarity": round(1.0 - dist, 3),
            }
        )
    return chunks


def _build_context(chunks: list[dict]) -> str:
    parts = []
    for i, c in enumerate(chunks, 1):
        label = c["source"].replace(".pdf", "")
        parts.append(f"[Excerpt {i} — {label}]\n{c['text']}")
    return "\n\n---\n\n".join(parts)


def query_stream(
    user_message: str,
    history: list[dict] | None = None,
) -> Generator[str, None, None]:
    """
    Stream a RAG-grounded Claude response.

    Args:
        user_message: The user's question (plain text).
        history: Prior turns as [{"role": "user"|"assistant", "content": str}, ...].
                 Do NOT include retrieved context in history — it's injected fresh each turn.
    """
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    chunks = retrieve(user_message)
    context = _build_context(chunks)

    # Build message list: prior history + current question with injected context
    messages: list[dict] = list(history or [])
    messages.append(
        {
            "role": "user",
            "content": (
                f"Retrieved context from the literature:\n\n"
                f"<context>\n{context}\n</context>\n\n"
                f"Question: {user_message}"
            ),
        }
    )

    with client.messages.stream(
        model=CLAUDE_MODEL,
        max_tokens=MAX_TOKENS,
        thinking={"type": "adaptive"},
        system=[
            {
                "type": "text",
                "text": SYSTEM_PROMPT,
                # Cache the system prompt — it's large and never changes per session
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=messages,
    ) as stream:
        for text in stream.text_stream:
            yield text
