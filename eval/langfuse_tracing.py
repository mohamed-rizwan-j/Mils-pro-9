"""Langfuse Cloud tracing for Midstone evaluation cases (Python SDK v4)."""
from __future__ import annotations

import os
import re
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from src.security import sanitize_for_storage

ROOT = Path(__file__).resolve().parent.parent
TRACE_ID_RE = re.compile(r"^[0-9a-f]{32}$")


class LangfuseConfigurationError(RuntimeError):
    """Configuration or SDK authentication failure; safe to show to the user."""


class TraceDeliveryError(RuntimeError):
    """A trace could not be confirmed as persisted by Langfuse Cloud."""


@dataclass(repr=False)
class LangfuseConfig:
    public_key: str = field(repr=False)
    secret_key: str = field(repr=False)
    host: str = "https://cloud.langfuse.com"


def config_from_environment(env: dict[str, str] | None = None) -> LangfuseConfig:
    """Load .env and validate credentials without ever formatting key values."""
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=False)
    values = os.environ if env is None else env
    public_key = values.get("LANGFUSE_PUBLIC_KEY", "").strip().strip('"\'')
    secret_key = values.get("LANGFUSE_SECRET_KEY", "").strip().strip('"\'')
    host = (values.get("LANGFUSE_BASE_URL") or values.get("LANGFUSE_HOST") or "https://cloud.langfuse.com").strip().strip('"\'')
    missing = [name for name, value in (("LANGFUSE_PUBLIC_KEY", public_key), ("LANGFUSE_SECRET_KEY", secret_key)) if not value]
    if missing:
        raise LangfuseConfigurationError(
            "Langfuse credentials are missing (" + ", ".join(missing) + "). Add them to the project .env: "
            "LANGFUSE_PUBLIC_KEY=..., LANGFUSE_SECRET_KEY=..., LANGFUSE_HOST=https://cloud.langfuse.com; "
            "then rerun the evaluation. No evaluation cases were executed."
        )
    if not host.startswith(("https://", "http://")):
        raise LangfuseConfigurationError("LANGFUSE_HOST must be an http(s) URL. No evaluation cases were executed.")
    return LangfuseConfig(public_key=public_key, secret_key=secret_key, host=host.rstrip("/"))


def _field(obj: Any, name: str, default: Any = None) -> Any:
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


class LangfuseCaseTrace:
    """One SDK-created root trace with verified Cloud delivery."""

    def __init__(self, owner: "LangfuseTracer", case: dict[str, Any], model: str,
                 forbidden_ids: set[str] | None = None):
        self.owner, self.case, self.model = owner, case, model
        self.forbidden_ids = forbidden_ids or set()
        self.trace_id: str | None = None
        self.root: Any = None
        self.context: Any = None
        self.delivery_verified = False

    def __enter__(self) -> "LangfuseCaseTrace":
        candidate = None
        for _ in range(10):
            candidate = self.owner.client.create_trace_id()
            if TRACE_ID_RE.fullmatch(str(candidate)) and candidate not in self.forbidden_ids:
                break
        else:
            raise TraceDeliveryError("Langfuse SDK failed to create a unique valid trace ID.")
        self.context = self.owner.client.start_as_current_observation(
            as_type="span",
            name=f"midstone-eval-{self.case['part']}",
            trace_context={"trace_id": candidate},
            input=sanitize_for_storage({"case_id": self.case["id"],
                                        "question": self.case.get("question", self.case.get("task"))}),
            metadata={"case_id": str(self.case["id"]),
                      "component": str(self.case["part"]).upper(),
                      "model": self.model},
        )
        self.root = self.context.__enter__()
        actual = self.owner.client.get_current_trace_id() or _field(self.root, "trace_id")
        if actual != candidate:
            self.context.__exit__(None, None, None)
            raise TraceDeliveryError("Langfuse did not activate the requested SDK trace context.")
        self.trace_id = actual
        return self

    def complete(self, result: dict[str, Any]) -> None:
        if self.root is None or self.trace_id is None:
            raise TraceDeliveryError("Cannot complete a Langfuse trace that did not start.")
        metadata = {
            "case_id": str(self.case["id"]), "component": str(self.case["part"]).upper(),
            "model": self.model, "latency_ms": str(result.get("latency_ms", "")),
        }
        usage: dict[str, int] = {}
        if isinstance(result.get("tokens_in"), int) and isinstance(result.get("tokens_out"), int):
            usage = {"input_tokens": result["tokens_in"], "output_tokens": result["tokens_out"]}
            metadata["tokens_in"] = str(result["tokens_in"])
            metadata["tokens_out"] = str(result["tokens_out"])
        else:
            metadata["token_usage_available"] = "false"
        self.root.update(output=sanitize_for_storage(result.get("output", result)), metadata=metadata,
                         usage_details=usage or None)
        for score_name in ("correct", "grounded"):
            score = result.get(score_name)
            if score is not None:
                self.owner.client.create_score(
                    name=score_name, value=1.0 if score is True else 0.0,
                    trace_id=self.trace_id, data_type="BOOLEAN",
                )

    def __exit__(self, exc_type, exc, tb) -> bool:
        if self.context is not None:
            return bool(self.context.__exit__(exc_type, exc, tb))
        return False

    def flush_and_verify(self) -> str:
        if self.trace_id is None:
            raise TraceDeliveryError("Langfuse root observation has no trace ID.")
        try:
            self.owner.client.flush()
        except Exception:
            raise TraceDeliveryError("Langfuse flush failed; trace delivery is not confirmed.") from None
        if self.owner.verify(self.trace_id, self.case["id"], self.case["part"]):
            self.delivery_verified = True
            return self.trace_id
        detail = getattr(self.owner, "last_verification_issue", "Langfuse did not return the trace")
        raise TraceDeliveryError(detail + "; delivery is not confirmed.")


class LangfuseTracer:
    def __init__(self, client: Any, host: str, *, verify_attempts: int = 5,
                 sleep: Callable[[float], None] = time.sleep):
        self.client, self.host = client, host.rstrip("/")
        self.verify_attempts, self.sleep = verify_attempts, sleep
        self.last_verification_issue = "no read-back was attempted"
        self.last_observation_summary: list[dict[str, Any]] = []
        try:
            from importlib.metadata import version
            self.sdk_version = version("langfuse")
        except Exception:
            self.sdk_version = "unknown"

    @classmethod
    def from_environment(cls) -> "LangfuseTracer":
        config = config_from_environment()
        # SDK 4 uses BASE_URL; assignment configuration uses HOST. Bridge the
        # requested variable to the SDK process environment without changing .env.
        os.environ["LANGFUSE_BASE_URL"] = config.host
        try:
            from langfuse import get_client
            client = get_client()
            if not client.auth_check():
                raise LangfuseConfigurationError("Langfuse authentication failed. Check the keys in .env.")
        except LangfuseConfigurationError:
            raise
        except Exception as exc:
            raise LangfuseConfigurationError(
                f"Langfuse Cloud could not be reached or authentication failed ({type(exc).__name__}). "
                "Check the configured host, credentials, and network, then rerun."
            ) from None
        return cls(client, config.host)

    def case(self, case: dict[str, Any], model: str, forbidden_ids: set[str] | None = None) -> LangfuseCaseTrace:
        return LangfuseCaseTrace(self, case, model, forbidden_ids)

    def verify(self, trace_id: str, case_id: str, part: str) -> bool:
        """Read the root observation back from Cloud and verify its case metadata."""
        self.last_verification_issue = "Langfuse returned no observations for this trace ID"
        self.last_observation_summary = []
        for attempt in range(self.verify_attempts):
            try:
                response = self.client.api.observations.get_many(
                    trace_id=trace_id, limit=100, fields="core,basic,metadata")
                observations = _field(response, "data", []) or []
                self.last_observation_summary = [{
                    "type": _field(obs, "type"),
                    "is_root_observation": _field(obs, "is_root_observation"),
                    "has_case_id": str((_field(obs, "metadata", {}) or {}).get("case_id", "")) == str(case_id),
                    "has_component": str((_field(obs, "metadata", {}) or {}).get("component", "")) == str(part).upper(),
                } for obs in observations]
                for observation in observations:
                    metadata = _field(observation, "metadata", {}) or {}
                    if (_field(observation, "trace_id") == trace_id
                            and _field(observation, "is_root_observation") is True
                            and str(metadata.get("case_id")) == str(case_id)
                            and str(metadata.get("component")) == str(part).upper()):
                        return True
                if observations:
                    self.last_verification_issue = "Langfuse returned observations, but root or case/component metadata did not match"
            except Exception:
                self.last_verification_issue = "Langfuse observation read-back failed"
            if attempt + 1 < self.verify_attempts:
                self.sleep(0.5 * (2 ** attempt))
        return False

    def trace_url(self, trace_id: str) -> str | None:
        try:
            return self.client.get_trace_url(trace_id=trace_id)
        except Exception:
            return None

    def flush(self) -> None:
        self.client.flush()


@contextmanager
def observe_step(name: str, as_type: str, input_value: Any):
    """Wrap an actually executed sub-operation as a child of the current root."""
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        yield None
        return
    context = None
    span = None
    try:
        from opentelemetry import trace
        has_active_span = trace.get_current_span().get_span_context().is_valid
    except Exception:
        has_active_span = False
    if not has_active_span:
        yield None
        return
    try:
        from langfuse import get_client
        client = get_client()
        context = client.start_as_current_observation(as_type=as_type, name=name,
                                                     input=sanitize_for_storage(input_value))
        span = context.__enter__()
    except Exception:
        # Continue the actual operation; delivery of the root trace is still verified.
        context, span = None, None
    try:
        yield span
    except BaseException as exc:
        if span is not None:
            try:
                span.update(level="ERROR", status_message=type(exc).__name__)
            except Exception:
                pass
        raise
    finally:
        if context is not None:
            try:
                context.__exit__(*sys.exc_info())
            except Exception:
                pass
