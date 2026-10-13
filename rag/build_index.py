"""Chunks the cached Wikivoyage corpus and builds a local Chroma
collection (rag/chroma_db/) using Chroma's built-in local ONNX embedding
function (all-MiniLM-L6-v2) — no API key, no torch.

Run: uv run python -m rag.build_index
"""

from pathlib import Path

import chromadb

CORPUS_DIR = Path(__file__).resolve().parent / "corpus" / "raw"
CHROMA_DIR = Path(__file__).resolve().parent / "chroma_db"
COLLECTION_NAME = "wikivoyage_destinations"

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list:
    """Greedily packs paragraphs into ~chunk_size character chunks, carrying
    a small overlap tail forward so retrieved chunks aren't hard-cut mid-idea.
    """
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]

    chunks = []
    current = ""

    for para in paragraphs:
        if len(current) + len(para) + 1 <= chunk_size:
            current = f"{current}\n{para}".strip()
        else:
            if current:
                chunks.append(current)
            tail = current[-overlap:] if current else ""
            current = f"{tail}\n{para}".strip()

    if current:
        chunks.append(current)

    return [c for c in chunks if len(c) > 50]


def build_index():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    article_paths = sorted(CORPUS_DIR.glob("*.txt"))

    ids, documents, metadatas = [], [], []

    for path in article_paths:
        destination_slug = path.stem
        text = path.read_text(encoding="utf-8")
        chunks = chunk_text(text)

        for i, chunk in enumerate(chunks):
            ids.append(f"{destination_slug}__{i}")
            documents.append(chunk)
            metadatas.append({
                "destination_slug": destination_slug,
                "chunk_index": i,
                "source": "wikivoyage",
            })

    # Chroma's add() batches internally, but the embedded ONNX model still
    # processes faster in smaller batches; 200 is a safe default.
    batch_size = 200
    for start in range(0, len(ids), batch_size):
        end = start + batch_size
        collection.add(
            ids=ids[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
        )

    print(
        f"Indexed {len(documents)} chunks from {len(article_paths)} articles "
        f"into '{COLLECTION_NAME}' at {CHROMA_DIR}"
    )

    return collection


if __name__ == "__main__":
    build_index()
