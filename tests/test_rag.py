import os

import pytest

from olist_assistant.rag.ingest import list_policies, load_policy_chunks
from olist_assistant.rag.retriever import format_hits, get_retriever, search_policies, tokenize


def test_all_chunks_have_citation_metadata():
    chunks = load_policy_chunks()
    assert len(chunks) > 30
    for c in chunks:
        for key in ("doc_id", "title", "category", "version", "effective_date", "section", "citation", "chunk_id"):
            assert c.metadata.get(key), (c.id, key)
    assert len({c.metadata["chunk_id"] for c in chunks}) == len(chunks)


def test_nine_policies():
    assert len(list_policies()) == 9


def test_tokenize_strips_accents_and_stopwords():
    assert tokenize("Les délais de livraison") == ["del", "livraison"]
    assert tokenize("rétracter")[0] == tokenize("rétractation")[0]


def test_bm25_finds_installments_policy():
    hits = get_retriever("bm25").search("paiement en plusieurs mensualités sans intérêts", k=3)
    assert hits[0].citation == "POL-PAY-003 §2"


def test_category_filter():
    hits = search_policies("remboursement", k=5, category="paiement", retriever="bm25")
    assert hits and all(h.doc.metadata["category"] == "paiement" for h in hits)


def test_hybrid_lexical_and_format():
    hits = get_retriever("hybrid_lexical").search("compensation retard livraison", k=3)
    assert hits[0].doc_id == "POL-SHP-002"
    assert "[POL-SHP-002 §" in format_hits(hits)


@pytest.mark.skipif(bool(os.getenv("CI")), reason="downloads a ~470 MB cross-encoder")
def test_cross_encoder_reranking_fixes_lexical_ranking():
    q = "Quand les vendeurs reçoivent-ils l'argent de leurs ventes ?"
    assert get_retriever("bm25").search(q, k=1)[0].doc_id != "POL-SEL-005"   # lexical match fails
    assert get_retriever("rerank_bm25").search(q, k=1)[0].citation == "POL-SEL-005 §5"
