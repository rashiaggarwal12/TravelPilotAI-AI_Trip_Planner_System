"""Retrieval eval: precision@k / recall@k over the RAG index (Phase 2).

METHODOLOGY: relevance is judged via keyword matching rather than manual
per-chunk human labeling, which isn't feasible at this scale. A chunk
counts as relevant to a query if it belongs to the query's target
destination AND contains at least one of the query's hand-picked
relevance keywords. This is a standard weak-supervision technique for
building retrieval eval sets cheaply — documented here as such, not
claimed as human gold labels.

This deliberately evaluates UNFILTERED whole-corpus retrieval (not
destination-filtered, which is what production actually uses via
rag/retriever.py's `destination=` argument). That's the harder, more
general case: it stresses whether the embedding model can semantically
disambiguate between destinations that share overlapping topics (e.g.
many destinations have both "beach" and "nightlife" content), not just
whether a metadata filter narrows things down.

Run: uv run python -m eval.retrieval_eval
"""

import json
from pathlib import Path

from eval.storage import save_eval_run
from rag.retriever import get_collection
from rag.utils import slugify

DATA_PATH = Path(__file__).resolve().parent / "data" / "retrieval_eval_set.json"


def _is_relevant(text: str, keywords: list) -> bool:
    lowered = text.lower()
    return any(kw.lower() in lowered for kw in keywords)


def _all_relevant_chunk_ids(destination_slug: str, keywords: list) -> set:
    collection = get_collection()
    results = collection.get(where={"destination_slug": destination_slug}, include=["documents"])

    return {
        id_
        for id_, doc in zip(results["ids"], results["documents"])
        if _is_relevant(doc, keywords)
    }


def evaluate_retrieval(k: int = None) -> dict:
    with open(DATA_PATH, encoding="utf-8") as f:
        eval_set = json.load(f)

    k = k or eval_set["k"]
    collection = get_collection()

    precisions, recalls = [], []
    per_query = []

    for item in eval_set["queries"]:
        destination_slug = slugify(item["destination"])
        keywords = item["relevance_keywords"]

        relevant_ids = _all_relevant_chunk_ids(destination_slug, keywords)

        results = collection.query(query_texts=[item["query"]], n_results=k)
        retrieved_ids = results["ids"][0]

        hits = [rid for rid in retrieved_ids if rid in relevant_ids]

        precision = len(hits) / k
        recall = (len(hits) / len(relevant_ids)) if relevant_ids else 0.0

        precisions.append(precision)
        recalls.append(recall)

        per_query.append({
            "query": item["query"],
            "destination": item["destination"],
            "precision_at_k": round(precision, 3),
            "recall_at_k": round(recall, 3),
            "n_relevant_total": len(relevant_ids),
            "n_relevant_retrieved": len(hits),
        })

    summary = {
        "k": k,
        "mean_precision_at_k": round(sum(precisions) / len(precisions), 3),
        "mean_recall_at_k": round(sum(recalls) / len(recalls), 3),
        "n_queries": len(eval_set["queries"]),
        "per_query": per_query,
    }

    save_eval_run("retrieval", summary)

    return summary


if __name__ == "__main__":
    import pprint

    pprint.pprint(evaluate_retrieval())
