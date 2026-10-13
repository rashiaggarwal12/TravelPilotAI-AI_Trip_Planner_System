"""Fetches real Wikivoyage articles for the destination catalog and caches
them locally as plain text (rag/corpus/raw/<slug>.txt).

HONESTY NOTE: this is real, licensed content — fetched live from the
public Wikivoyage MediaWiki API, not synthetic or scraped from a paid
source. Wikivoyage content is CC BY-SA 3.0; see https://en.wikivoyage.org.

Run: uv run python -m rag.ingest
"""

import time
from pathlib import Path

import requests

from rag.data.destination_wikivoyage_titles import DESTINATION_TO_WIKIVOYAGE_TITLE
from rag.utils import slugify

WIKIVOYAGE_API = "https://en.wikivoyage.org/w/api.php"
CORPUS_DIR = Path(__file__).resolve().parent / "corpus" / "raw"
REQUEST_TIMEOUT = 15
MIN_ARTICLE_CHARS = 500

# Wikimedia's API etiquette policy rejects requests without a descriptive
# User-Agent (blocks default python-requests UA with a 403).
HEADERS = {
    "User-Agent": "TravelPilotAI-RAGIngest/1.0 (portfolio project; contact: aggarwalrashi2005@gmail.com)"
}


def fetch_article(title: str) -> str | None:
    params = {
        "action": "query",
        "prop": "extracts",
        "explaintext": 1,
        "redirects": 1,
        "titles": title,
        "format": "json",
    }
    response = requests.get(WIKIVOYAGE_API, params=params, headers=HEADERS, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    pages = response.json().get("query", {}).get("pages", {})

    for page in pages.values():
        if "missing" in page:
            return None
        return (page.get("extract") or "").strip() or None

    return None


def main():
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)

    fetched, skipped = [], []

    for destination, title in DESTINATION_TO_WIKIVOYAGE_TITLE.items():
        text = fetch_article(title)

        if not text or len(text) < MIN_ARTICLE_CHARS:
            print(f"SKIP  {destination} (article too short or missing)")
            skipped.append(destination)
            continue

        out_path = CORPUS_DIR / f"{slugify(destination)}.txt"
        out_path.write_text(text, encoding="utf-8")
        print(f"OK    {destination}: {len(text):,} chars -> {out_path.name}")
        fetched.append(destination)

        time.sleep(0.3)  # be polite to the public API

    print(
        f"\nFetched {len(fetched)}/{len(DESTINATION_TO_WIKIVOYAGE_TITLE)} articles."
        f"{' Skipped: ' + ', '.join(skipped) if skipped else ''}"
    )


if __name__ == "__main__":
    main()
