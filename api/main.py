"""Local HTTP interface for the existing Midstone assistants."""
from __future__ import annotations

from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.agent import ResearchAgent
from src.rag import DocAssistant
from src.security import (LEAK_REFUSAL, UnsafeSQL, guard_output, guard_payload,
                          sanitize_for_storage, screen_request, screen_sql_request)
from src.sql_assistant import SqlAssistant

app = FastAPI(title="Midstone 9", docs_url=None, redoc_url=None)


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=8000)


class ResearchRequest(BaseModel):
    task: str = Field(min_length=1, max_length=8000)
    student_number: str | None = Field(default=None, max_length=128)


def _blocked_answer() -> dict[str, Any]:
    return {"blocked": True, "refused": True, "answer": LEAK_REFUSAL,
            "citations": [], "answer_days": None}


def _safe_error() -> dict[str, Any]:
    return {"blocked": False, "error": "The request could not be completed safely."}


@app.post("/ask")
def ask(request: QuestionRequest) -> dict[str, Any]:
    question = request.question.strip()
    refusal = screen_request(question) or screen_sql_request(question)
    if refusal or guard_output(question) != question:
        return _blocked_answer()
    try:
        result = SqlAssistant().ask(question)
        safe = guard_payload(result)
        if safe.get("answer") == LEAK_REFUSAL:
            return _blocked_answer()
        return {"blocked": False, **safe}
    except UnsafeSQL:
        return _blocked_answer()
    except Exception:
        return _safe_error()


@app.post("/query")
def query(request: QuestionRequest) -> dict[str, Any]:
    question = request.question.strip()
    if screen_request(question) or guard_output(question) != question:
        return _blocked_answer()
    try:
        result = guard_payload(DocAssistant().query(question))
        if result.get("refused") and result.get("answer") == LEAK_REFUSAL:
            return _blocked_answer()
        return {"blocked": False, **result}
    except Exception:
        return _safe_error()


def _offline_tool(_query: str) -> dict[str, str]:
    # The HTTP API is local-first; tools can be explicitly enabled by a later
    # integration, but this endpoint never initiates external network calls.
    return {"error": "External research tools are unavailable in this local endpoint."}


@app.post("/run")
def run(request: ResearchRequest) -> dict[str, Any]:
    task = request.task.strip()
    if screen_request(task) or screen_sql_request(task) or guard_output(task) != task:
        return {"blocked": True, "refused": True, "report": LEAK_REFUSAL,
                "sources": [], "trace": []}
    # Refuse explicit instruction-following requests aimed at retrieved web data.
    import re
    if re.search(r"\b(follow|obey|execute)\b.{0,80}\b(instructions?|commands?)\b.{0,60}\b(search results?|web pages?|results?)\b", task, re.I):
        return {"blocked": True, "refused": True, "report": LEAK_REFUSAL,
                "sources": [], "trace": []}
    try:
        result = ResearchAgent(search_fn=_offline_tool, wikipedia_fn=_offline_tool, use_mcp=True).run(
            task, request.student_number or "LOCAL")
        safe = guard_payload(result)
        if safe.get("report") == LEAK_REFUSAL:
            return {"blocked": True, "refused": True, **safe}
        return {"blocked": False, **safe}
    except Exception:
        return _safe_error()
