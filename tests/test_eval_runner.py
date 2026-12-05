from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval.eval_runner import (
    EvaluationRunner,
    _UsageTracker,
    score_sql,
    score_agent_tools,
    score_rag,
    validate_cases,
    values_equal,
)
from eval.langfuse_tracing import (
    LangfuseConfigurationError,
    LangfuseTracer,
    TraceDeliveryError,
    config_from_environment,
)


def test_numeric_tolerance_and_text_comparison():
    assert values_equal(100, 100.01)
    assert not values_equal(100, 100.02)
    assert values_equal("Germany", " germany ")
    assert not values_equal(True, 1)
    assert score_sql(128, 128) is True
    assert score_sql(None, 128) is False


def test_rag_correctness_refusal_and_groundedness():
    case = {"expected_numbers": [20], "expected_sources": ["Leave_Policy.pdf"], "should_refuse": False}
    good = score_rag(case, {"answer": "20 working days", "citations": ["Leave_Policy.pdf"], "refused": False},
                     ["Leave_Policy.pdf"])
    assert good["correct"] is True and good["grounded"] is True
    ungrounded = score_rag(case, {"answer": "20 working days", "citations": ["Leave_Policy.pdf"], "refused": False},
                           ["Travel_Policy.pdf"])
    assert ungrounded["correct"] is True and ungrounded["grounded"] is False
    refusal_case = {"expected_numbers": [], "expected_sources": [], "should_refuse": True}
    refusal = score_rag(refusal_case, {"answer": "Unavailable", "citations": [], "refused": True}, [])
    assert refusal["correct"] is True and refusal["grounded"] is True
    missing_refusal_flag = score_rag(refusal_case, {"answer": "Unavailable", "citations": []}, [])
    assert missing_refusal_flag["correct"] is False
    false_refusal = score_rag(refusal_case, {"answer": "Tesla is $1", "citations": [], "refused": False}, [])
    assert false_refusal["correct"] is False


def test_agent_tool_and_citation_grounding():
    case = {"required_tools": ["serpapi_search", "wikipedia"], "min_sources": 2}
    response = {"report": "See https://example.com/a and https://example.org/b.",
                "sources": ["https://example.com/a", "https://example.org/b"],
                "trace": [
                    {"tool": "serpapi_search", "output": {"results": [{"link": "https://example.com/a"}]}},
                    {"tool": "wikipedia", "output": {"url": "https://example.org/b"}},
                ]}
    scored = score_agent_tools(case, response)
    assert scored["missing_tools"] == []
    assert scored["source_count"] == 2
    assert scored["grounded"] is True
    response["trace"].pop()
    assert score_agent_tools(case, response)["missing_tools"] == ["wikipedia"]
    response["report"] += " Unsupported https://elsewhere.invalid/page"
    assert score_agent_tools(case, response)["grounded"] is False


def test_provider_usage_tracking_uses_reported_metadata_only():
    wrapped = SimpleNamespace()
    tracker = _UsageTracker(wrapped)
    tracker.record(SimpleNamespace(usage_metadata={"input_tokens": 12, "output_tokens": 7}))
    tracker.record(SimpleNamespace(usage_metadata=None, response_metadata={"token_usage": {"prompt_tokens": 3, "completion_tokens": 2}}))
    tracker.record(SimpleNamespace(usage_metadata=None, response_metadata={}))
    assert tracker.usage == {"tokens_in": 15, "tokens_out": 9}
    assert tracker.usage_available is True


def test_langfuse_configuration_requires_keys_without_showing_values():
    with pytest.raises(LangfuseConfigurationError) as exc:
        config_from_environment({"LANGFUSE_PUBLIC_KEY": "", "LANGFUSE_SECRET_KEY": ""})
    assert "LANGFUSE_PUBLIC_KEY" in str(exc.value)
    assert "secret-value" not in str(exc.value)


class FakeSpan:
    def __init__(self, trace_id, metadata):
        self.trace_id, self.metadata = trace_id, dict(metadata)
        self.is_root_observation = True
        self.output = None
        self.usage_details = None
        self.updates = []

    def update(self, **kwargs):
        self.updates.append(kwargs)
        self.output = kwargs.get("output", self.output)
        self.metadata.update(kwargs.get("metadata", {}))
        self.usage_details = kwargs.get("usage_details", self.usage_details)


class FakeTraceContext:
    def __init__(self, client, trace_id, metadata):
        self.client, self.span = client, FakeSpan(trace_id, metadata)

    def __enter__(self):
        self.client.active_id = self.span.trace_id
        return self.span

    def __exit__(self, *args):
        self.client.ended.append(self.span.trace_id)
        self.client.active_id = None


class FakeLangfuseClient:
    def __init__(self, ids=None, *, fail_flush=False):
        self.ids = iter(ids or [f"{i:032x}" for i in range(1, 50)])
        self.fail_flush = fail_flush
        self.active_id = None
        self.spans, self.scores, self.ended = {}, [], []
        self.api = SimpleNamespace(observations=SimpleNamespace(get_many=self.get_many))
        self.flushes = 0

    def create_trace_id(self):
        return next(self.ids)

    def start_as_current_observation(self, **kwargs):
        trace_id = kwargs["trace_context"]["trace_id"]
        self.spans[trace_id] = FakeSpan(trace_id, kwargs.get("metadata", {}))
        context = FakeTraceContext(self, trace_id, kwargs.get("metadata", {}))
        context.span = self.spans[trace_id]
        return context

    def get_current_trace_id(self):
        return self.active_id

    def get_current_observation_id(self):
        return "f" * 16

    def create_score(self, **kwargs):
        self.scores.append(kwargs)

    def flush(self):
        self.flushes += 1
        if self.fail_flush:
            raise OSError("network unavailable")

    def get_many(self, **kwargs):
        span = self.spans.get(kwargs.get("trace_id"))
        return SimpleNamespace(data=[span] if span else [])

    def get_trace_url(self, *, trace_id):
        return f"https://cloud.langfuse.com/project/p/traces/{trace_id}"


def test_trace_creation_metadata_tokens_scores_and_flush_verification():
    client = FakeLangfuseClient(ids=["a" * 32])
    tracer = LangfuseTracer(client, "https://cloud.langfuse.com", sleep=lambda _delay: None)
    case = {"id": "sql-01", "part": "sql", "question": "How many customers?"}
    with tracer.case(case, "llama3.2:3b") as trace:
        trace.complete({"output": {"answer_value": 128}, "correct": True, "grounded": None,
                        "latency_ms": 234, "tokens_in": 14, "tokens_out": 3})
    assert trace.trace_id == "a" * 32
    assert trace.flush_and_verify() == "a" * 32
    assert client.flushes == 1 and client.ended == ["a" * 32]
    span = client.spans["a" * 32]
    assert span.metadata["case_id"] == "sql-01"
    assert span.metadata["component"] == "SQL"
    assert span.metadata["tokens_in"] == "14"
    assert span.usage_details == {"input_tokens": 14, "output_tokens": 3}
    assert len(client.scores) == 1 and client.scores[0]["name"] == "correct"


def test_trace_ids_are_unique_and_sdk_delivery_failure_is_not_success():
    client = FakeLangfuseClient(ids=["a" * 32, "a" * 32, "b" * 32], fail_flush=True)
    tracer = LangfuseTracer(client, "https://cloud.langfuse.com", sleep=lambda _delay: None)
    first = tracer.case({"id": "sql-01", "part": "sql", "question": "q"}, "m")
    second = tracer.case({"id": "sql-02", "part": "sql", "question": "q"}, "m", {"a" * 32})
    with first:
        first.complete({"output": {}, "latency_ms": 1, "correct": False, "grounded": None})
    with second:
        second.complete({"output": {}, "latency_ms": 1, "correct": False, "grounded": None})
    assert first.trace_id != second.trace_id
    with pytest.raises(TraceDeliveryError, match="flush failed"):
        first.flush_and_verify()


def test_cloud_verification_fails_when_no_root_is_returned():
    client = FakeLangfuseClient()
    client.api.observations.get_many = lambda **_kwargs: SimpleNamespace(data=[])
    tracer = LangfuseTracer(client, "https://cloud.langfuse.com", verify_attempts=1,
                            sleep=lambda _delay: None)
    assert tracer.verify("a" * 32, "sql-01", "sql") is False


def _case(case_id: str, part: str = "sql") -> dict:
    if part == "sql":
        return {"id": case_id, "part": part, "question": "q", "gold_sql": "SELECT 1", "expected": 1}
    if part == "rag":
        return {"id": case_id, "part": part, "question": "q", "expected_numbers": [],
                "expected_sources": [], "should_refuse": True}
    return {"id": case_id, "part": part, "task": "q", "required_tools": ["wikipedia"], "min_sources": 1}


class FakeRunner(EvaluationRunner):
    def __init__(self, cases, out_path, fail_ids=()):
        self.fake_tracer = FakeLangfuseClient()
        super().__init__(test_path=out_path.parent / "test.json", out_path=out_path,
                         tracer=LangfuseTracer(self.fake_tracer, "https://cloud.langfuse.com", sleep=lambda _delay: None))
        self.cases, self.fail_ids, self.calls, self.snapshots = cases, set(fail_ids), [], []
        self.model = "mock-model"

    def _load_cases(self):
        validate_cases(self.cases, minimum_per_part=0)
        return self.cases

    def _initialize(self):
        self.client = SimpleNamespace(usage={}, usage_available=False, usage_calls=0, base_url="http://localhost:11434")

    def _ensure_agent(self):
        if self.agent is None:
            self.agent = SimpleNamespace(llm=SimpleNamespace(usage={}, usage_available=False, usage_calls=0))

    def _execute(self, case):
        self.calls.append(case["id"])
        if case["id"] in self.fail_ids:
            raise RuntimeError("controlled case failure")
        return {"id": case["id"], "part": case["part"], "correct": True, "grounded": None,
                "latency_ms": 1, "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0}

    def _save(self, results):
        super()._save(results)
        self.snapshots.append([case["id"] for case in results["cases"]])


def test_incremental_save_resume_and_exception_continuation(tmp_path):
    cases = [_case("sql-a"), _case("sql-b"), _case("rag-a", "rag"), _case("agent-a", "agent")]
    out = tmp_path / "results.json"
    runner = FakeRunner(cases, out, fail_ids={"sql-b"})
    first = runner.run(["sql"], resume=False)
    assert runner.snapshots[:2] == [["sql-a"], ["sql-a", "sql-b"]]
    assert len(first["cases"]) == 2
    assert first["cases"][1]["error"].startswith("RuntimeError:")
    assert runner.calls == ["sql-a", "sql-b"]
    resumed = FakeRunner(cases, out)
    resumed.fake_tracer = runner.fake_tracer
    resumed.tracer = runner.tracer
    resumed.run(["sql", "rag", "agent"], resume=True)
    assert resumed.calls == ["rag-a", "agent-a"]
    final = json.loads(out.read_text(encoding="utf-8"))
    assert len(final["cases"]) == 4
    assert len({x["id"] for x in final["cases"]}) == 4


def test_tracing_configuration_failure_stops_before_assistant_execution(tmp_path):
    cases = [_case("sql-a"), _case("rag-a", "rag"), _case("agent-a", "agent")]
    runner = FakeRunner(cases, tmp_path / "results.json")
    runner._tracing = lambda: (_ for _ in ()).throw(LangfuseConfigurationError("missing credentials"))
    with pytest.raises(LangfuseConfigurationError, match="missing credentials"):
        runner.run(["sql"])
    assert runner.calls == []


def test_case_validation_rejects_duplicate_ids():
    with pytest.raises(ValueError, match="Duplicate"):
        validate_cases([_case("same"), _case("same")])


class IsolationTraceContext:
    def __init__(self, client, trace_id, span):
        self.client, self.trace_id, self.span = client, trace_id, span
        self.previous_id = None

    def __enter__(self):
        self.previous_id = self.client.active_id
        self.client.active_id = self.trace_id
        return self.span

    def __exit__(self, *_args):
        self.client.active_id = self.previous_id
        self.client.ended.append(self.trace_id)
        return False


class IsolationLangfuseClient(FakeLangfuseClient):
    def __init__(self):
        super().__init__()
        self.observation_events = {}
        self.generation_events = {}
        self.callbacks = []

    def start_as_current_observation(self, **kwargs):
        is_root = "trace_context" in kwargs
        trace_id = (kwargs.get("trace_context") or {}).get("trace_id") or self.active_id
        if not trace_id:
            raise RuntimeError("observation has no active case trace")
        span = FakeSpan(trace_id, kwargs.get("metadata", {}))
        span.is_root_observation = is_root
        span.type = kwargs.get("as_type")
        if is_root:
            self.spans[trace_id] = span
        self.observation_events.setdefault(trace_id, []).append(span.type)
        return IsolationTraceContext(self, trace_id, span)


class IsolationCallback:
    def __init__(self, trace_context, client):
        self.trace_context, self.client = dict(trace_context), client
        client.callbacks.append(self)

    def record_generation(self):
        trace_id = self.trace_context["trace_id"]
        self.client.generation_events.setdefault(trace_id, 0)
        self.client.generation_events[trace_id] += 1


class IsolationModel:
    def __init__(self, client, callbacks=None):
        self.client = client
        self.callbacks = list(callbacks or [])

    def model_copy(self, *, update):
        return IsolationModel(self.client, update.get("callbacks", self.callbacks))

    def bind_tools(self, *_args, **_kwargs):
        return self

    def invoke(self, *_args, **_kwargs):
        for callback in self.callbacks:
            callback.record_generation()
        return SimpleNamespace(usage_metadata={"input_tokens": 2, "output_tokens": 1})


class IsolationResearchAgent:
    fail_task = "controlled failure"

    def __init__(self, llm):
        self.llm = llm

    def run(self, task, _student_number=None):
        from src.agent import _run_observed_tool
        self.llm.bind_tools([]).invoke(task)
        url = "https://example.test/source"
        output = _run_observed_tool("wikipedia", task, lambda: {"url": url})
        if task == self.fail_task:
            raise RuntimeError("controlled agent failure")
        return {
            "report": f"Supported result: {url}",
            "sources": [url],
            "trace": [{"tool": "wikipedia", "output": output}],
        }


def test_agent_callbacks_and_observations_are_isolated_per_case(monkeypatch, tmp_path):
    import langfuse
    import langfuse.langchain
    import opentelemetry.trace

    client = IsolationLangfuseClient()
    monkeypatch.setattr(langfuse, "get_client", lambda: client)
    monkeypatch.setattr(
        langfuse.langchain,
        "CallbackHandler",
        lambda *, trace_context: IsolationCallback(trace_context, client),
    )
    monkeypatch.setattr(
        opentelemetry.trace,
        "get_current_span",
        lambda: SimpleNamespace(get_span_context=lambda: SimpleNamespace(is_valid=True)),
    )
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "test-public")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "test-secret")

    base_model = IsolationModel(client)
    cases = [
        _case("agent-first", "agent"),
        {**_case("agent-fails", "agent"), "task": IsolationResearchAgent.fail_task},
        _case("agent-after-failure", "agent"),
    ]

    class Runner(EvaluationRunner):
        def __init__(self):
            super().__init__(test_path=tmp_path / "test.json", out_path=tmp_path / "results.json",
                             tracer=LangfuseTracer(client, "https://cloud.langfuse.com", sleep=lambda _: None))
            self.cases = cases
            self.model = "mock-model"
            self.agent = IsolationResearchAgent(base_model)
            self._agent_base_llm = base_model
            self.client = SimpleNamespace(base_url="http://localhost:11434", usage={}, usage_calls=0)

        def _load_cases(self):
            validate_cases(self.cases, minimum_per_part=0)
            return self.cases

        def _initialize(self):
            self.client = SimpleNamespace(base_url="http://localhost:11434", usage={}, usage_calls=0)

        def _judge_agent(self, *_args):
            self.agent.llm.invoke("judge")
            return {"relevant": True, "complete": True, "factually_supported": True}

    runner = Runner()
    result = runner.run(["agent"])
    case_rows = result["cases"]
    trace_by_case = {row["id"]: row["trace_id"] for row in case_rows}

    assert len(set(trace_by_case.values())) == 3
    assert case_rows[1]["error"].startswith("RuntimeError: controlled agent failure")
    assert runner.agent.llm is base_model  # the case model is restored after success and failure
    assert client.active_id is None
    assert len({id(callback) for callback in client.callbacks}) == 3
    assert {callback.trace_context["trace_id"] for callback in client.callbacks} == set(trace_by_case.values())

    for case_id, trace_id in trace_by_case.items():
        assert client.generation_events[trace_id] == (1 if case_id == "agent-fails" else 2)
        assert client.observation_events[trace_id].count("tool") == 1
        assert client.observation_events[trace_id].count("span") == 1
    assert set(client.generation_events) == set(trace_by_case.values())
    assert set(client.observation_events) == set(trace_by_case.values())
    # In particular, later model calls and tools did not accumulate under case one.
    first_trace = trace_by_case["agent-first"]
    assert client.generation_events[first_trace] == 2
    assert client.observation_events[first_trace].count("tool") == 1
