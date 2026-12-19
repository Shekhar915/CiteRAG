from citerag.ingestion.chunker import Chunk
from citerag.retrieval.fusion import reciprocal_rank_fusion
from citerag.retrieval.vectorstore import SearchHit


def hit(index, score=1.0):
    return SearchHit(Chunk(text=str(index), source="d.txt", index=index, start=0, end=1), score)


def test_chunk_in_both_lists_beats_chunk_in_one():
    vector = [hit(1), hit(2), hit(3)]
    keyword = [hit(3), hit(4)]
    fused = reciprocal_rank_fusion([vector, keyword], top_k=4)
    assert fused[0].chunk.index == 3


def test_agreement_on_top_rank_wins():
    fused = reciprocal_rank_fusion([[hit(1), hit(2)], [hit(1), hit(3)]], top_k=3)
    assert fused[0].chunk.index == 1


def test_duplicates_are_merged_and_top_k_applies():
    fused = reciprocal_rank_fusion([[hit(1), hit(2)], [hit(1), hit(2)]], top_k=1)
    assert len(fused) == 1


def test_empty_rankings_give_empty_result():
    assert reciprocal_rank_fusion([[], []]) == []


def test_top_k_zero_returns_nothing():
    assert reciprocal_rank_fusion([[hit(0)]], top_k=0) == []


def test_single_ranking_keeps_its_order():
    ranking = [hit(0), hit(1), hit(2)]
    assert [h.chunk.index for h in reciprocal_rank_fusion([ranking], top_k=3)] == [0, 1, 2]


def test_fused_scores_are_positive_and_descending():
    fused = reciprocal_rank_fusion([[hit(0), hit(1)], [hit(1), hit(2)]], top_k=3)
    scores = [h.score for h in fused]
    assert all(s > 0 for s in scores) and scores == sorted(scores, reverse=True)


def test_top_k_larger_than_candidates_returns_all_unique_hits():
    fused = reciprocal_rank_fusion([[hit(0), hit(1)], [hit(1), hit(2)]], top_k=50)
    assert sorted(h.chunk.index for h in fused) == [0, 1, 2]


def test_duplicate_hits_in_one_ranking_appear_once():
    fused = reciprocal_rank_fusion([[hit(0), hit(0), hit(1)]], top_k=5)
    assert sorted(h.chunk.index for h in fused) == [0, 1]


def test_fusion_returns_the_original_chunks():
    fused = reciprocal_rank_fusion([[hit(3)]], top_k=1)
    assert fused[0].chunk.text == "3"
