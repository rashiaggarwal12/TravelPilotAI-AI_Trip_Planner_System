"""Phase 2: RAG retrieval over the local Chroma Wikivoyage index.

Includes a regression test for a real concurrency bug found during live
testing: LangGraph's ToolNode can run several tool calls from one
specialist turn concurrently (e.g. attractions + restaurants + activities
at once), which raced to construct the first chromadb.PersistentClient
and failed with "Could not connect to tenant default_tenant".
"""

from concurrent.futures import ThreadPoolExecutor

from rag.retriever import (
    get_collection,
    is_destination_indexed,
    resolve_destination_slug,
    retrieve,
)


def test_known_destination_is_indexed():
    assert is_destination_indexed("Goa, India") is True


def test_unknown_destination_is_not_indexed():
    assert is_destination_indexed("Atlantis") is False


def test_shortened_destination_name_still_resolves():
    """Regression test: a specialist agent called a search tool with just
    "Goa" instead of the catalog's "Goa, India", so exact-slug matching
    silently missed the indexed corpus and fell back to live web search
    even though Goa was indexed. Prefix-matching must catch this.
    """
    assert resolve_destination_slug("Goa") == "goa_india"
    assert is_destination_indexed("Goa") is True


def test_shortened_destination_name_filters_retrieval_correctly():
    hits = retrieve("best beaches", k=3, destination="Goa")

    assert len(hits) == 3
    for hit in hits:
        assert hit["metadata"]["destination_slug"] == "goa_india"


def test_unrelated_short_name_does_not_false_positive_match():
    # "Go" shouldn't spuriously match "goa_india" or anything else.
    assert resolve_destination_slug("Go") is None


def test_retrieve_returns_relevant_chunks_for_known_destination():
    hits = retrieve("best beaches and nightlife", k=3, destination="Goa, India")

    assert len(hits) == 3
    for hit in hits:
        assert hit["metadata"]["destination_slug"] == "goa_india"
        assert hit["score"] > 0


def test_concurrent_first_access_does_not_race(monkeypatch):
    """Regression test: reset the module singletons so this simulates the
    cold-start race that crashed the multi-agent pipeline in live testing.
    """
    import rag.retriever as retriever_module

    monkeypatch.setattr(retriever_module, "_client", None)
    monkeypatch.setattr(retriever_module, "_collection", None)

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(get_collection) for _ in range(8)]
        collections = [f.result() for f in futures]

    # No exceptions raised, and every thread got the same singleton instance.
    assert all(c is collections[0] for c in collections)
