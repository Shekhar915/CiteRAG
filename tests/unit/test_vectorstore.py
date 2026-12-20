import pytest

from citerag.ingestion.chunker import Chunk
from citerag.retrieval.vectorstore import InMemoryVectorStore, cosine


def make_chunk(text, index=0):
    return Chunk(text=text, source="d.txt", index=index, start=0, end=len(text))


def test_cosine_of_identical_and_orthogonal_vectors():
    assert cosine([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine([0, 0], [1, 1]) == 0.0


def test_search_returns_best_match_first():
    store = InMemoryVectorStore()
    store.add([make_chunk("cats", 0), make_chunk("dogs", 1)], [[1, 0], [0, 1]])
    hits = store.search([0.9, 0.1], top_k=2)
    assert hits[0].chunk.text == "cats"
    assert hits[0].score > hits[1].score


def test_top_k_limits_results():
    store = InMemoryVectorStore()
    store.add([make_chunk(str(i), i) for i in range(5)], [[1, i] for i in range(5)])
    assert len(store.search([1, 0], top_k=2)) == 2


def test_add_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        InMemoryVectorStore().add([make_chunk("a")], [])

def test_remove_source_deletes_only_that_document():
    store = InMemoryVectorStore()
    a = Chunk(text="a", source="one.txt", index=0, start=0, end=1)
    b = Chunk(text="b", source="two.txt", index=0, start=0, end=1)
    store.add([a, b], [[1, 0], [1, 0]])
    assert store.remove_source("one.txt") == 1
    assert store.remove_source("missing.txt") == 0
    assert [h.chunk.source for h in store.search([1, 0])] == ["two.txt"]


def test_search_can_filter_by_source():
    store = InMemoryVectorStore()
    a = Chunk(text="a", source="one.txt", index=0, start=0, end=1)
    b = Chunk(text="b", source="two.txt", index=0, start=0, end=1)
    store.add([a, b], [[1, 0], [1, 0]])
    hits = store.search([1, 0], top_k=5, source="two.txt")
    assert [h.chunk.source for h in hits] == ["two.txt"]

def test_cosine_with_zero_vector_is_zero():
    assert cosine([0.0, 0.0], [1.0, 2.0]) == 0.0


def test_search_on_empty_store_returns_nothing():
    assert InMemoryVectorStore().search([1.0, 0.0], top_k=3) == []


def test_results_are_sorted_best_first():
    store = InMemoryVectorStore()
    store.add([make_chunk("a", 0), make_chunk("b", 1), make_chunk("c", 2)],
              [[0.0, 1.0], [1.0, 0.0], [0.7, 0.7]])
    scores = [h.score for h in store.search([1.0, 0.0], top_k=3)]
    assert scores == sorted(scores, reverse=True)


def test_removing_an_unknown_source_is_a_no_op():
    store = InMemoryVectorStore()
    store.add([make_chunk("a")], [[1.0, 0.0]])
    store.remove_source("missing.txt")
    assert len(store.search([1.0, 0.0], top_k=5)) == 1


def test_large_top_k_returns_all_chunks():
    store = InMemoryVectorStore()
    store.add([make_chunk("a", 0), make_chunk("b", 1)], [[1.0, 0.0], [0.0, 1.0]])
    assert len(store.search([1.0, 0.0], top_k=50)) == 2


def test_source_filter_with_unknown_source_returns_nothing():
    store = InMemoryVectorStore()
    store.add([make_chunk("a")], [[1.0, 0.0]])
    assert store.search([1.0, 0.0], top_k=3, source="missing.txt") == []


def test_cosine_is_symmetric():
    a, b = [1.0, 2.0, 3.0], [3.0, 1.0, 0.5]
    assert cosine(a, b) == pytest.approx(cosine(b, a))


def test_cosine_ignores_vector_magnitude():
    assert cosine([1.0, 1.0], [5.0, 5.0]) == pytest.approx(1.0)


def test_opposite_vectors_score_minus_one():
    assert cosine([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(-1.0)


def test_search_hits_carry_the_stored_chunk():
    store = InMemoryVectorStore()
    chunk = make_chunk("stored text", 4)
    store.add([chunk], [[1.0, 0.0]])
    assert store.search([1.0, 0.0], top_k=1)[0].chunk == chunk
