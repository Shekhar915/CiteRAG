from types import SimpleNamespace

from citerag.agent.pipeline import QAPipeline
from citerag.core.config import Settings
from citerag.retrieval.bm25 import BM25Index
from citerag.retrieval.vectorstore import InMemoryVectorStore


class FakeEmbedder:
    def _vec(self, text):
        return [1.0, 0.0] if "refund" in text.lower() else [0.0, 1.0]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class FakeLLM:
    def invoke(self, messages):
        return SimpleNamespace(content="Refunds take 14 days [1].")


def make_pipeline():
    return QAPipeline(
        embedder=FakeEmbedder(),
        store=InMemoryVectorStore(),
        bm25=BM25Index(),
        llm=FakeLLM(),
        settings=Settings(_env_file=None),
    )


def test_ingest_then_ask_returns_cited_answer(tmp_path):
    doc = tmp_path / "policy.txt"
    doc.write_text("Refund requests are processed within 14 days.", encoding="utf-8")
    pipeline = make_pipeline()

    assert pipeline.ingest(doc) == 1
    response = pipeline.ask("How long do refunds take?")

    assert response.grounded is True
    assert response.citations[0].source == "policy.txt"


def test_reingesting_unchanged_file_is_skipped(tmp_path):
    doc = tmp_path / "policy.txt"
    doc.write_text("Refund requests are processed within 14 days.", encoding="utf-8")
    pipeline = make_pipeline()

    assert pipeline.ingest(doc) == 1
    assert pipeline.is_up_to_date(doc) is True
    assert pipeline.ingest(doc) == 0
    assert len(pipeline.list_documents()) == 1


def test_changed_file_replaces_old_chunks(tmp_path):
    doc = tmp_path / "policy.txt"
    doc.write_text("Refund requests take 14 days.", encoding="utf-8")
    pipeline = make_pipeline()
    pipeline.ingest(doc)

    doc.write_text("Refund requests take 30 days now.", encoding="utf-8")
    assert pipeline.is_up_to_date(doc) is False
    assert pipeline.ingest(doc) == 1

    hits = pipeline.bm25.search("refund", top_k=10)
    assert len(hits) == 1
    assert "30 days" in hits[0].chunk.text
    assert pipeline.list_documents()[0].chunks == 1


def test_delete_document_removes_it_from_search(tmp_path):
    doc = tmp_path / "policy.txt"
    doc.write_text("Refund requests take 14 days.", encoding="utf-8")
    pipeline = make_pipeline()
    pipeline.ingest(doc)

    assert pipeline.delete_document("policy.txt") is True
    assert pipeline.delete_document("policy.txt") is False
    assert pipeline.list_documents() == []
    assert pipeline.ask("How long do refunds take?").grounded is False


def test_ask_agentic_runs_end_to_end(tmp_path):
    class GradingLLM:
        def invoke(self, messages):
            if "judge whether" in messages[0][1]:
                return SimpleNamespace(content="yes")
            return SimpleNamespace(content="Refunds take 14 days [1].")

    doc = tmp_path / "policy.txt"
    doc.write_text("Refund requests are processed within 14 days.", encoding="utf-8")
    pipeline = make_pipeline()
    pipeline.llm = GradingLLM()
    pipeline.ingest(doc)

    response = pipeline.ask_agentic("How long do refunds take?")

    assert response.grounded is True
    assert response.citations[0].source == "policy.txt"


def test_ask_with_nothing_indexed_is_ungrounded():
    response = make_pipeline().ask("anything at all")
    assert response.grounded is False
    assert response.citations == []


def test_list_documents_reports_chunk_counts(tmp_path):
    pipeline = make_pipeline()
    for name in ("a.txt", "b.txt"):
        doc = tmp_path / name
        doc.write_text("Refund requests take 14 days.", encoding="utf-8")
        pipeline.ingest(doc)

    docs = {d.name: d.chunks for d in pipeline.list_documents()}
    assert docs == {"a.txt": 1, "b.txt": 1}


def test_ask_respects_top_k(tmp_path):
    pipeline = make_pipeline()
    for i in range(4):
        doc = tmp_path / f"d{i}.txt"
        doc.write_text(f"Refund note number {i}", encoding="utf-8")
        pipeline.ingest(doc)
    assert len(pipeline.ask("refund", top_k=2).citations) <= 2


def test_documents_are_listed_alphabetically(tmp_path):
    pipeline = make_pipeline()
    for name in ("b.txt", "a.txt", "c.txt"):
        doc = tmp_path / name
        doc.write_text("Refund policy", encoding="utf-8")
        pipeline.ingest(doc)
    assert [d.name for d in pipeline.list_documents()] == ["a.txt", "b.txt", "c.txt"]


def test_document_hash_changes_when_content_changes(tmp_path):
    doc = tmp_path / "policy.txt"
    doc.write_text("Refund requests take 14 days.", encoding="utf-8")
    pipeline = make_pipeline()
    pipeline.ingest(doc)
    first = pipeline.list_documents()[0].sha256
    doc.write_text("Refund requests take 30 days.", encoding="utf-8")
    pipeline.ingest(doc)
    assert pipeline.list_documents()[0].sha256 != first
