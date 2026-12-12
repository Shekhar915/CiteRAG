import pytest

from citerag.evaluation.dataset import load_golden


def test_load_golden_reads_items_and_skips_blank_lines(tmp_path):
    f = tmp_path / "g.jsonl"
    f.write_text(
        '{"question": "q1", "source": "a.md", "evidence": "x"}\n\n'
        '{"question": "q2", "source": "b.md", "evidence": "y"}\n',
        encoding="utf-8",
    )
    items = load_golden(f)
    assert [i.question for i in items] == ["q1", "q2"]
    assert items[1].source == "b.md"


def test_bad_line_reports_line_number(tmp_path):
    f = tmp_path / "g.jsonl"
    f.write_text('{"question": "q1"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        load_golden(f)


def test_repository_golden_set_is_valid():
    from pathlib import Path

    items = load_golden(Path(__file__).resolve().parents[2] / "evals" / "golden.jsonl")
    assert len(items) >= 10
    assert all(i.evidence for i in items)


def test_golden_questions_are_unique():
    from pathlib import Path

    items = load_golden(Path(__file__).resolve().parents[2] / "evals" / "golden.jsonl")
    questions = [i.question for i in items]
    assert len(questions) == len(set(questions))


def test_every_golden_source_exists_in_the_corpus_and_contains_its_evidence():
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / "evals"
    for item in load_golden(root / "golden.jsonl"):
        text = (root / "corpus" / item.source).read_text(encoding="utf-8")
        assert item.evidence.lower() in " ".join(text.lower().split()), item.question


def test_load_golden_reads_non_ascii_text(tmp_path):
    f = tmp_path / "g.jsonl"
    f.write_text('{"question": "¿Cuánto cuesta?", "source": "a.md", "evidence": "12 €"}\n', encoding="utf-8")
    assert load_golden(f)[0].question == "¿Cuánto cuesta?"


def test_invalid_json_line_is_reported(tmp_path):
    f = tmp_path / "g.jsonl"
    f.write_text("not json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        load_golden(f)
