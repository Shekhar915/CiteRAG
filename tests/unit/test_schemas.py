import pytest
from pydantic import ValidationError

from citerag.schemas.qa import AskRequest, AskResponse, Citation


def test_ask_request_defaults():
    assert AskRequest(question="What is RAG?").top_k == 5


def test_ask_request_rejects_short_question_and_bad_top_k():
    with pytest.raises(ValidationError):
        AskRequest(question="hi")
    with pytest.raises(ValidationError):
        AskRequest(question="valid question", top_k=0)


def test_ask_response_holds_citations():
    response = AskResponse(answer="x", citations=[Citation(source="a.pdf", chunk_index=2, page=3)])
    assert response.citations[0].source == "a.pdf"
    assert response.grounded is True

def test_citation_page_must_be_positive():
    with pytest.raises(ValidationError):
        Citation(source="a.pdf", chunk_index=0, page=0)


def test_ask_response_defaults_to_grounded_with_no_citations():
    response = AskResponse(answer="ok")
    assert response.grounded is True and response.citations == []


def test_ask_request_accepts_the_longest_allowed_question():
    assert AskRequest(question="x" * 2000).question == "x" * 2000


def test_citation_snippet_defaults_to_empty():
    assert Citation(source="a.md", chunk_index=0).snippet == ""


def test_top_k_boundaries_are_accepted():
    assert AskRequest(question="valid question", top_k=1).top_k == 1
    assert AskRequest(question="valid question", top_k=20).top_k == 20


def test_citation_chunk_index_cannot_be_negative():
    with pytest.raises(ValidationError):
        Citation(source="a.md", chunk_index=-1)


def test_citation_serialises_to_a_plain_dict():
    data = Citation(source="a.md", chunk_index=2, page=4, snippet="x").model_dump()
    assert data == {"source": "a.md", "chunk_index": 2, "page": 4, "snippet": "x"}


def test_ask_request_is_not_agentic_by_default():
    assert AskRequest(question="valid question").agentic is False


def test_three_character_question_is_the_minimum():
    assert AskRequest(question="abc").question == "abc"
