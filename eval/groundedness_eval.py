"""Groundedness / hallucination-rate eval: RAG-grounded vs ungrounded
generation (Phase 2).

METHODOLOGY: groundedness is scored via n-gram overlap between the
generated answer and the actual retrieved source chunks — the fraction of
the answer's 4-word n-grams that also appear in the source text. This is
a lightweight, deterministic, zero-cost proxy for "is this claim actually
supported by the retrieved passage," not an LLM-as-judge score (kept out
deliberately to stay within Groq's free-tier daily token budget).
hallucination_rate is defined as 1 - groundedness_score.

RESUMABLE BY DESIGN: each (destination, question) pair is a separate item
persisted to SQLite as soon as both its grounded and ungrounded answers
are generated and scored. If the free-tier daily token cap is hit
mid-run, nothing already-scored is lost — just re-run this script later
to pick up where it left off.

Run: uv run python -m eval.groundedness_eval
"""

import json
from pathlib import Path

from langchain_core.messages import HumanMessage

from eval.storage import (
    ensure_groundedness_items,
    get_all_groundedness_items,
    get_pending_groundedness_items,
    save_eval_run,
    save_groundedness_item_result,
)
from logger.logging import get_logger
from rag.retriever import retrieve
from utils.model_loader import ModelLoader

logger = get_logger(__name__)

DATA_PATH = Path(__file__).resolve().parent / "data" / "groundedness_eval_set.json"

N_GRAM = 4
RETRIEVAL_K = 4


def _ngrams(text: str, n: int = N_GRAM) -> set:
    words = text.lower().split()
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def groundedness_score(answer: str, source_texts: list) -> float:
    answer_ngrams = _ngrams(answer)
    if not answer_ngrams:
        return 0.0

    source_ngrams = set()
    for text in source_texts:
        source_ngrams |= _ngrams(text)

    supported = answer_ngrams & source_ngrams
    return len(supported) / len(answer_ngrams)


def _score_item(llm, destination: str, question: str) -> dict:
    hits = retrieve(question, k=RETRIEVAL_K, destination=destination)
    source_texts = [h["text"] for h in hits]
    context = "\n\n".join(source_texts)

    grounded_prompt = (
        "Using ONLY the following travel-guide excerpts, answer the "
        "question in 2-3 sentences. If the excerpts don't cover it, say so.\n\n"
        f"Excerpts:\n{context}\n\nQuestion: {question}"
    )
    ungrounded_prompt = (
        f"Answer this travel question in 2-3 sentences using your own knowledge: {question}"
    )

    grounded_answer = llm.invoke([HumanMessage(content=grounded_prompt)]).content
    ungrounded_answer = llm.invoke([HumanMessage(content=ungrounded_prompt)]).content

    g_score = groundedness_score(grounded_answer, source_texts)
    u_score = groundedness_score(ungrounded_answer, source_texts)

    return {
        "grounded_answer": grounded_answer,
        "ungrounded_answer": ungrounded_answer,
        "grounded_hallucination_rate": round(1 - g_score, 3),
        "ungrounded_hallucination_rate": round(1 - u_score, 3),
    }


def run_pending(model_provider: str = "groq", max_items=None) -> dict:
    with open(DATA_PATH, encoding="utf-8") as f:
        eval_set = json.load(f)

    ensure_groundedness_items(eval_set["queries"])

    pending = get_pending_groundedness_items()
    if max_items:
        pending = pending[:max_items]

    llm = ModelLoader(model_provider=model_provider).load_llm()

    completed, errors = 0, 0

    for item in pending:
        try:
            result = _score_item(llm, item["destination"], item["question"])
        except Exception as e:
            logger.warning(
                "Groundedness eval item failed (destination=%r, question=%r): %s — will retry on next run.",
                item["destination"], item["question"], e,
            )
            errors += 1
            continue

        save_groundedness_item_result(item["destination"], item["question"], result)
        completed += 1

    return {"attempted": len(pending), "completed": completed, "errors": errors}


def summarize() -> dict:
    items = get_all_groundedness_items()
    done = [i for i in items if i["completed_at"] is not None]

    summary = {
        "n_total_items": len(items),
        "n_completed_items": len(done),
        "mean_grounded_hallucination_rate": None,
        "mean_ungrounded_hallucination_rate": None,
        "hallucination_reduction_pct": None,
        "items": items,
    }

    if done:
        mean_grounded = sum(i["grounded_hallucination_rate"] for i in done) / len(done)
        mean_ungrounded = sum(i["ungrounded_hallucination_rate"] for i in done) / len(done)

        reduction_pct = 0.0
        if mean_ungrounded > 0:
            reduction_pct = round((mean_ungrounded - mean_grounded) / mean_ungrounded * 100, 1)

        summary["mean_grounded_hallucination_rate"] = round(mean_grounded, 3)
        summary["mean_ungrounded_hallucination_rate"] = round(mean_ungrounded, 3)
        summary["hallucination_reduction_pct"] = reduction_pct

    save_eval_run("groundedness", summary)

    return summary


def main():
    run_result = run_pending()
    print("Run result:", run_result)

    summary = summarize()
    print(f"Completed {summary['n_completed_items']}/{summary['n_total_items']} items")
    print("mean_grounded_hallucination_rate:", summary["mean_grounded_hallucination_rate"])
    print("mean_ungrounded_hallucination_rate:", summary["mean_ungrounded_hallucination_rate"])
    print("hallucination_reduction_pct:", summary["hallucination_reduction_pct"])


if __name__ == "__main__":
    main()
