from types import SimpleNamespace

from src import retriever

def test_cached_model_and_existing_faiss_retriever():
    assert retriever._cached_embedding_model()
    docs=retriever.retrieve_documents("How many days of paid sick leave do employees receive?")
    assert docs
    assert all(hasattr(d,"page_content") for d in docs)
    assert all(d.metadata.get("source") for d in docs)
    assert any("Leave_Policy.pdf"==d.metadata["source"] for d in docs)

def test_rag_answer_prompt_uses_retrieved_evidence(monkeypatch):
    docs=retriever.retrieve_documents("How many days of paid sick leave do employees receive?")
    seen={}
    class FakeModel:
        def invoke(self,prompt):
            seen["prompt"]=prompt
            return SimpleNamespace(content="Employees receive 8 paid sick leave days. [Leave_Policy.pdf]")
    monkeypatch.setattr(retriever,"chat_model",lambda:FakeModel())
    result=retriever.answer_question("How many days of paid sick leave do employees receive?")
    assert "8 paid sick leave days" in result["answer"]
    assert "Leave_Policy.pdf" in result["sources"]
    assert "Employees receive 8 days of paid sick leave" in seen["prompt"]
    assert "Do not invent page numbers" in seen["prompt"]

def test_rag_returns_unavailable_when_retrieval_is_empty(monkeypatch):
    monkeypatch.setattr(retriever,"retrieve_documents",lambda _question:[])
    assert retriever.answer_question("unrelated question")=={
        "answer":"The information is unavailable in the indexed documents.","sources":[]}
