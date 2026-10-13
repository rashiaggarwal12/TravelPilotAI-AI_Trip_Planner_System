"""Query-time retrieval over the local Chroma Wikivoyage index. Never
retrains/re-embeds the corpus — reads the persisted index built by
rag/build_index.py.
"""

import threading
from pathlib import Path
from typing import Optional

import chromadb

from rag.utils import slugify

CHROMA_DIR = Path(__file__).resolve().parent / "chroma_db"
COLLECTION_NAME = "wikivoyage_destinations"

_client = None
_collection = None
_indexed_slugs = None
_init_lock = threading.Lock()


def get_collection():
    """Lazily builds the singleton Chroma client/collection.

    LangGraph's ToolNode can run several tool calls from one specialist
    turn concurrently across worker threads (e.g. attractions + restaurants
    + activities at once), so the first-ever access races to construct
    chromadb.PersistentClient. That race manifested as a real bug: a
    "Could not connect to tenant default_tenant" error under concurrent
    first use. Double-checked locking avoids it.
    """
    global _client, _collection
    if _collection is None:
        with _init_lock:
            if _collection is None:
                _client = chromadb.PersistentClient(path=str(CHROMA_DIR))
                _collection = _client.get_collection(COLLECTION_NAME)
    return _collection


def get_indexed_destination_slugs() -> set:
    global _indexed_slugs
    if _indexed_slugs is None:
        collection = get_collection()
        metadatas = collection.get(include=["metadatas"])["metadatas"]
        _indexed_slugs = {m["destination_slug"] for m in metadatas}
    return _indexed_slugs


def resolve_destination_slug(destination: str) -> Optional[str]:
    """Matches a possibly-shortened destination name (e.g. an agent saying
    "Goa" instead of the catalog's "Goa, India") against indexed slugs.

    Real gap found during the architecture eval: exact-slug matching
    silently missed indexed content whenever a specialist didn't use the
    exact "City, Country" string, quietly falling back to live search
    even though the destination was actually indexed.
    """
    query_slug = slugify(destination)
    indexed_slugs = get_indexed_destination_slugs()

    if query_slug in indexed_slugs:
        return query_slug

    for slug in indexed_slugs:
        if slug.startswith(f"{query_slug}_") or query_slug.startswith(f"{slug}_"):
            return slug

    return None


def is_destination_indexed(destination: str) -> bool:
    return resolve_destination_slug(destination) is not None


def retrieve(query: str, k: int = 5, destination: Optional[str] = None) -> list:
    collection = get_collection()

    where = None
    if destination:
        resolved_slug = resolve_destination_slug(destination) or slugify(destination)
        where = {"destination_slug": resolved_slug}

    results = collection.query(query_texts=[query], n_results=k, where=where)

    hits = []
    for id_, doc, meta, dist in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        hits.append({
            "id": id_,
            "text": doc,
            "metadata": meta,
            "score": round(1 - dist, 4),  # cosine distance -> similarity
        })

    return hits
