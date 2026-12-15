from citerag.evaluation.__main__ import main
from citerag.evaluation.dataset import GoldenItem
from citerag.evaluation.runner import EvalReport, HashingEmbedder, evaluate, is_relevant, passes_gate
from citerag.ingestion.chunker import Chunk
from citerag.retrieval.vectorstore import SearchHit


def hit(text, source="a.md"):
    return SearchHit(Chunk(text=text, source=source, index=0, start=0, end=len(text)), 1.0)


ITEM = GoldenItem("q", "a.md", "30 days")


def test_relevance_needs_matching_source_and_evidence():
    assert is_relevant(hit("within 30 days"), ITEM)
    assert not is_relevant(hit("within 30 days", source="b.md"), ITEM)
    assert not is_relevant(hit("nothing here"), ITEM)


def test_evaluate_scores_rank_and_lists_misses():
    answers = {"q": [hit("noise"), hit("30 days")], "lost": [hit("noise")]}
    items = [ITEM, GoldenItem("lost", "a.md", "30 days")]
    report = evaluate(lambda q, k: answers[q], items, k=5)
    assert report.hit_rate == 0.5
    assert report.mrr == 0.25
    assert report.misses == ["lost"]


def test_gate_fails_below_threshold():
    report = EvalReport(k=5, total=10, hit_rate=0.7, mrr=0.5)
    assert passes_gate(report, 0.6, 0.4) is True
    assert passes_gate(report, 0.8, 0.4) is False


def test_hashing_embedder_is_deterministic_and_normalised():
    e = HashingEmbedder()
    assert e.embed_query("refund policy") == e.embed_query("refund policy")
    assert abs(sum(v * v for v in e.embed_query("refund policy")) - 1.0) < 1e-9


def test_cli_passes_on_repository_golden_set(capsys):
    assert main([]) == 0
    assert "PASS" in capsys.readouterr().out


def test_cli_fails_when_threshold_is_impossible():
    assert main(["--min-mrr", "1.1"]) == 1


def test_report_format_lists_misses():
    text = EvalReport(k=5, total=2, hit_rate=0.5, mrr=0.25, misses=["lost question"]).format()
    assert "hit rate @5: 0.500" in text
    assert "lost question" in text


def test_empty_golden_set_scores_zero():
    report = evaluate(lambda q, k: [], [], k=5)
    assert (report.total, report.hit_rate, report.mrr) == (0, 0.0, 0.0)


def test_report_to_json_round_trips():
    import json

    data = json.loads(EvalReport(k=3, total=4, hit_rate=0.75, mrr=0.5, misses=["q"]).to_json())
    assert data == {"k": 3, "total": 4, "hit_rate": 0.75, "mrr": 0.5, "misses": ["q"]}


def test_cli_writes_json_report(tmp_path):
    import json

    out = tmp_path / "report.json"
    assert main(["--output", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["total"] >= 10 and data["hit_rate"] >= 0.8


def test_cli_reports_missing_corpus_folder(tmp_path, capsys):
    assert main(["--corpus", str(tmp_path / "missing")]) == 2
    assert "corpus folder not found" in capsys.readouterr().out


def test_cli_rejects_non_positive_k(capsys):
    assert main(["--k", "0"]) == 2
    assert "--k must be at least 1" in capsys.readouterr().out


def test_gate_passes_exactly_at_the_threshold():
    report = EvalReport(k=5, total=10, hit_rate=0.8, mrr=0.6)
    assert passes_gate(report, 0.8, 0.6) is True


def test_evidence_matching_ignores_case():
    assert is_relevant(hit("Within 30 DAYS of purchase"), ITEM)


def test_rank_two_gives_half_reciprocal_rank():
    report = evaluate(lambda q, k: [hit("noise"), hit("30 days")], [ITEM], k=5)
    assert report.mrr == 0.5 and report.hit_rate == 1.0


def test_hashing_embedder_respects_dimension_setting():
    assert len(HashingEmbedder(dims=32).embed_query("anything")) == 32


def test_similar_texts_score_higher_than_unrelated_ones():
    from citerag.retrieval.vectorstore import cosine

    e = HashingEmbedder()
    query = e.embed_query("refund within thirty days")
    close = e.embed_documents(["refunds are issued within thirty days"])[0]
    far = e.embed_documents(["express shipping costs twelve euros"])[0]
    assert cosine(query, close) > cosine(query, far)


def test_cli_reports_missing_golden_file(tmp_path, capsys):
    assert main(["--golden", str(tmp_path / "nope.jsonl")]) == 2
    assert "golden file not found" in capsys.readouterr().out


def test_cli_skips_unsupported_corpus_files(tmp_path, capsys):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a.txt").write_text("Express shipping costs 12 EUR", encoding="utf-8")
    (corpus / "junk.bin").write_bytes(b"\x00\x01")
    golden = tmp_path / "g.jsonl"
    golden.write_text(
        '{"question": "How much is express shipping?", "source": "a.txt", "evidence": "12 EUR"}\n',
        encoding="utf-8",
    )
    assert main(["--corpus", str(corpus), "--golden", str(golden)]) == 0
    assert "skipped junk.bin" in capsys.readouterr().out


def test_empty_golden_file_fails_the_gate(tmp_path):
    golden = tmp_path / "g.jsonl"
    golden.write_text("", encoding="utf-8")
    assert main(["--golden", str(golden)]) == 1


def test_cli_ignores_subfolders_in_the_corpus(tmp_path):
    corpus = tmp_path / "corpus"
    (corpus / "nested").mkdir(parents=True)
    (corpus / "a.txt").write_text("Express shipping costs 12 EUR", encoding="utf-8")
    golden = tmp_path / "g.jsonl"
    golden.write_text(
        '{"question": "How much is express shipping?", "source": "a.txt", "evidence": "12 EUR"}\n',
        encoding="utf-8",
    )
    assert main(["--corpus", str(corpus), "--golden", str(golden)]) == 0


def test_report_without_misses_has_no_missed_section():
    text = EvalReport(k=5, total=3, hit_rate=1.0, mrr=1.0).format()
    assert "missed questions" not in text
    assert "questions: 3" in text


def test_embedding_empty_text_gives_a_zero_vector():
    assert set(HashingEmbedder(dims=8).embed_query("")) == {0.0}


def test_hashing_embedder_is_stable_across_instances():
    assert HashingEmbedder().embed_query("refund") == HashingEmbedder().embed_query("refund")


def test_evaluate_passes_k_to_the_retriever():
    seen = []

    def retriever(question, k):
        seen.append(k)
        return []

    evaluate(retriever, [ITEM], k=7)
    assert seen == [7]
