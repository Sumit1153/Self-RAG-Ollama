"""The graph is tested with a fake model and retriever, so Ollama is not needed."""
from types import SimpleNamespace

from langchain_core.documents import Document

import self_rag
from evaluate import is_correct


class FakeLLM:
    def __init__(self, decide=True, relevant=True, support=("fully_supported",), useful=(True,)):
        self.values = {
            self_rag.RetrieveDecision: [decide],
            self_rag.Relevance: [relevant],
            self_rag.Support: list(support),
            self_rag.Usefulness: list(useful),
            self_rag.Query: ["better query"],
        }

    def with_structured_output(self, schema):
        def invoke(_):
            values = self.values[schema]
            value = values.pop(0) if len(values) > 1 else values[0]
            return schema(**{next(iter(schema.model_fields)): value})

        return SimpleNamespace(invoke=invoke)

    def invoke(self, _):
        return SimpleNamespace(content="an answer")


class FakeRetriever:
    def invoke(self, query):
        return [Document(page_content="some context")]


def run(**kwargs):
    app = self_rag.build_graph(FakeLLM(**kwargs), FakeRetriever())
    return self_rag.answer_question(app, "question")


def count(result, prefix):
    return sum(line.startswith(prefix) for line in result["trace"])


def test_direct_answer_skips_retrieval():
    result = run(decide=False)
    assert result["answer"] == "an answer"
    assert count(result, "retrieved") == 0


def test_supported_and_useful_answer_is_returned():
    result = run()
    assert result["answer"] == "an answer"
    assert count(result, "retrieved") == 1


def test_unsupported_answer_is_revised():
    result = run(support=("partially_supported", "fully_supported"))
    assert result["revisions"] == 1


def test_useless_answer_rewrites_the_query():
    result = run(useful=(False, True))
    assert result["rewrites"] == 1
    assert result["query"] == "better query"


def test_no_relevant_chunks_gives_up_after_the_limit():
    result = run(relevant=False)
    assert result["answer"] == self_rag.NO_ANSWER
    assert result["rewrites"] == self_rag.MAX_REWRITES


def test_never_supported_answer_is_not_returned():
    result = run(support=("no_support",))
    assert result["answer"] == self_rag.NO_ANSWER


def test_number_must_match_exactly():
    assert is_correct("It is 6 months.", "6")
    assert not is_correct("It is 60 days.", "6")
    assert is_correct("Above Rs. 1,000.", "1000")
