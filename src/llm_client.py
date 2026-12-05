"""Reusable OpenAI-compatible chat client with streaming, retries, and tools."""
from __future__ import annotations

import json
import inspect
import logging
import os
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable, Iterable, Mapping

import openai
from dotenv import load_dotenv
from src.security import LEAK_REFUSAL, guard_output, leaks, sanitize_for_storage, wrap_untrusted

load_dotenv()
logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 5


@dataclass
class Reply:
    content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    model: str = ""
    streamed: bool = False
    chunks: int = 0
    latency_ms: int = 0
    usage: dict[str, int] | None = None


def _token_usage(value: Any) -> dict[str, int] | None:
    """Extract provider-reported prompt/completion counts without estimating."""
    if value is None:
        return None
    def read(*names: str):
        for name in names:
            item = value.get(name) if isinstance(value, dict) else getattr(value, name, None)
            if item is not None:
                return item
        return None
    prompt = read("prompt_tokens", "input_tokens", "prompt_eval_count", "tokens_in")
    completion = read("completion_tokens", "output_tokens", "eval_count", "tokens_out")
    if prompt is None or completion is None:
        return None
    try:
        prompt, completion = int(prompt), int(completion)
    except (TypeError, ValueError, OverflowError):
        return None
    if prompt < 0 or completion < 0:
        return None
    return {"tokens_in": prompt, "tokens_out": completion}


class RunLog:
    """Append JSON serializable events to a JSON Lines file."""

    def __init__(self, path: str | os.PathLike[str] | None = None):
        self.path = os.fspath(path) if path is not None else None

    def write(self, **event: Any) -> None:
        if self.path is None:
            return
        with open(self.path, "a", encoding="utf-8") as log_file:
            log_file.write(json.dumps(sanitize_for_storage(event), ensure_ascii=False, default=str) + "\n")


def _retry_after_seconds(error: openai.RateLimitError) -> float | None:
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    value = headers.get("retry-after") or headers.get("Retry-After")
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        try:
            retry_at = parsedate_to_datetime(str(value))
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            return max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return None


def _tool_call(call_id: str | None, name: str | None, arguments: str | dict[str, Any] | None) -> dict[str, Any]:
    if isinstance(arguments, str):
        arguments = json.loads(arguments or "{}")
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        raise ValueError("Tool call arguments must decode to a JSON object.")
    if not name:
        raise ValueError("The model returned a tool call without a function name.")
    return {"id": call_id or f"call_{uuid.uuid4().hex}", "name": name, "arguments": arguments}


class LLMClient:
    """Chat against any OpenAI-compatible endpoint, including local Ollama."""

    def __init__(
        self,
        log: RunLog | None = None,
        *,
        max_attempts: int = MAX_ATTEMPTS,
        sleep: Callable[[float], None] | None = None,
        client: Any | None = None,
    ):
        load_dotenv()
        self.base_url = (os.getenv("LLM_BASE_URL") or os.getenv("OLLAMA_BASE_URL")
                         or "http://localhost:11434/v1")
        # Keep the client fallback aligned with src.config and the project's
        # documented local Ollama setup.
        self.model = os.getenv("LLM_MODEL") or os.getenv("OLLAMA_MODEL") or "llama3.2:3b"
        self.api_key = os.getenv("LLM_API_KEY") or "ollama"
        if not 1 <= max_attempts <= MAX_ATTEMPTS:
            raise ValueError(f"max_attempts must be between 1 and {MAX_ATTEMPTS}")
        self.max_attempts = max_attempts
        self._sleep = sleep
        self._client = client or openai.OpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
            max_retries=0,
            timeout=float(os.getenv("LLM_TIMEOUT", "300")),
        )
        self.create = self._client.chat.completions.create
        self.log = log or RunLog()
        self.usage = {"tokens_in": 0, "tokens_out": 0}
        self.usage_available = False
        self.usage_calls = 0

    def _record_usage(self, usage: Any) -> None:
        parsed = _token_usage(usage)
        if parsed is not None:
            self.usage["tokens_in"] += parsed["tokens_in"]
            self.usage["tokens_out"] += parsed["tokens_out"]
            self.usage_available = True
            self.usage_calls += 1

    def _langfuse_generation(self, messages: list[dict[str, Any]]):
        """Create a generation only inside the evaluation's active root trace."""
        if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
            return None
        try:
            from opentelemetry import trace
            if not trace.get_current_span().get_span_context().is_valid:
                return None
            from langfuse import get_client
            client = get_client()
            context = client.start_as_current_observation(
                as_type="generation", name="llm-chat", model=self.model,
                input=sanitize_for_storage(messages))
            return client, context, context.__enter__()
        except Exception:
            # Tracing is observational; assistant behavior stays available. The
            # enclosing evaluation trace still has to pass Cloud verification.
            return None

    @staticmethod
    def _finish_langfuse_generation(generation: Any, reply: Reply | None,
                                    error: BaseException | None = None) -> None:
        if generation is None:
            return
        _client, context, span = generation
        try:
            if error is not None:
                span.update(level="ERROR", status_message=type(error).__name__)
            elif reply is not None:
                usage = None
                if reply.usage:
                    usage = {"input_tokens": reply.usage["tokens_in"],
                             "output_tokens": reply.usage["tokens_out"]}
                span.update(output=sanitize_for_storage({"content": reply.content, "tool_calls": reply.tool_calls}),
                            usage_details=usage)
        except Exception:
            pass
        finally:
            try:
                context.__exit__(type(error) if error else None, error,
                                 error.__traceback__ if error else None)
            except Exception:
                pass

    def _call(self, **kwargs: Any) -> Any:
        for attempt in range(1, self.max_attempts + 1):
            try:
                return self.create(model=self.model, **kwargs)
            except openai.RateLimitError as error:
                if getattr(error, "status_code", None) != 429:
                    raise
                if attempt == self.max_attempts:
                    raise
                delay = _retry_after_seconds(error)
                if delay is None:
                    # Exponential backoff: 1, 2, 4, and 8 seconds for retries.
                    delay = float(2 ** (attempt - 1))
                logger.warning("LLM rate limited; retrying attempt %s/%s in %.2f seconds", attempt, self.max_attempts, delay)
                self.log.write(event="retry", status=429, attempt=attempt, wait_s=float(delay))
                if self._sleep is None:
                    time.sleep(delay)
                else:
                    self._sleep(delay)

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        stream: bool = True,
        on_token: Callable[[str], None] | None = None,
    ) -> Reply:
        generation = self._langfuse_generation(messages)
        try:
            reply = self._chat_impl(messages, tools=tools, stream=stream, on_token=on_token)
        except BaseException as exc:
            self._finish_langfuse_generation(generation, None, exc)
            raise
        if guard_output(reply.content) != reply.content or leaks(reply.tool_calls):
            reply.content = LEAK_REFUSAL
            reply.tool_calls = []
        self._finish_langfuse_generation(generation, reply)
        return reply

    def _chat_impl(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        stream: bool = True,
        on_token: Callable[[str], None] | None = None,
    ) -> Reply:
        started = time.perf_counter()
        params: dict[str, Any] = {"messages": messages, "stream": stream}
        if tools:
            params["tools"] = tools
        reply = Reply(streamed=stream, model=self.model)

        if not stream:
            response = self._call(**params)
            self._record_usage(getattr(response, "usage", None))
            reply.usage = _token_usage(getattr(response, "usage", None))
            choices = getattr(response, "choices", None) or []
            if choices:
                message = choices[0].message
                reply.content = message.content or ""
                reply.tool_calls = [
                    _tool_call(call.id, call.function.name, call.function.arguments)
                    for call in (message.tool_calls or [])
                ]
            reply.model = getattr(response, "model", None) or self.model
        else:
            content: list[str] = []
            calls_by_index: dict[int, dict[str, str]] = {}
            last_model: str | None = None
            for chunk in self._call(**params):
                reply.chunks += 1
                usage = _token_usage(getattr(chunk, "usage", None))
                if usage is not None:
                    # Streaming providers usually attach usage once, on their final chunk.
                    reply.usage = usage
                last_model = getattr(chunk, "model", None) or last_model
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                delta = choices[0].delta
                token = getattr(delta, "content", None)
                if token:
                    content.append(token)
                for call_delta in getattr(delta, "tool_calls", None) or []:
                    slot = calls_by_index.setdefault(call_delta.index, {"id": "", "name": "", "arguments": ""})
                    if call_delta.id:
                        slot["id"] += call_delta.id
                    function_delta = call_delta.function
                    if function_delta:
                        if function_delta.name:
                            slot["name"] += function_delta.name
                        if function_delta.arguments:
                            slot["arguments"] += function_delta.arguments
            reply.content = "".join(content)
            reply.tool_calls = [
                _tool_call(call["id"], call["name"], call["arguments"])
                for _, call in sorted(calls_by_index.items())
            ]
            reply.model = last_model or self.model
            self._record_usage(reply.usage)
            if on_token is not None:
                filtered = guard_output(reply.content)
                if filtered != reply.content:
                    reply.content = filtered
                    on_token(filtered)
                else:
                    for safe_token in content:
                        on_token(safe_token)

        reply.latency_ms = int((time.perf_counter() - started) * 1000)
        return reply


class Conversation:
    """A persistent message history and allowlisted function calling loop."""

    def __init__(
        self,
        client: LLMClient,
        system: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        functions: Mapping[str, Callable[..., Any]] | None = None,
        conversation_id: str | None = None,
        max_tool_rounds: int = 8,
    ):
        self.client = client
        self.id = conversation_id or str(uuid.uuid4())
        self.messages: list[dict[str, Any]] = []
        self.history = self.messages  # Backward-compatible alias for the starter module.
        self.tools = tools
        self.functions = dict(functions or {})
        self.turn = 0
        self.max_tool_rounds = max_tool_rounds
        if system:
            self.add_system_message(system)

    def add_message(self, role: str, content: Any, **fields: Any) -> dict[str, Any]:
        if role not in {"system", "user", "assistant", "tool"}:
            raise ValueError(f"Unsupported conversation role: {role}")
        message = {"role": role, "content": content, **fields}
        self.messages.append(message)
        return message

    def add_system_message(self, content: str) -> dict[str, Any]:
        return self.add_message("system", content)

    def add_user_message(self, content: str) -> dict[str, Any]:
        return self.add_message("user", content)

    def add_assistant_message(self, content: str, **fields: Any) -> dict[str, Any]:
        return self.add_message("assistant", content, **fields)

    def add_tool_message(self, content: str, tool_call_id: str, name: str | None = None) -> dict[str, Any]:
        fields: dict[str, Any] = {"tool_call_id": tool_call_id}
        if name:
            fields["name"] = name
        return self.add_message("tool", content, **fields)

    def get_messages(self) -> list[dict[str, Any]]:
        return [dict(message) for message in self.messages]

    def ask(
        self,
        text: str,
        on_token: Callable[[str], None] | None = None,
        *,
        allow_tools: bool = True,
    ) -> str:
        self.turn += 1
        self.add_user_message(text)
        self.client.log.write(conversation_id=self.id, turn=self.turn, role="user", content=text)

        for _ in range(self.max_tool_rounds + 1):
            reply = self.client.chat(
                self.messages,
                tools=self.tools if allow_tools else None,
                stream=True,
                on_token=on_token,
            )
            base_event = {
                "conversation_id": self.id,
                "turn": self.turn,
                "role": "assistant",
                "content": reply.content,
                "streamed": reply.streamed,
                "chunks": reply.chunks,
                "model": reply.model,
                "latency_ms": reply.latency_ms,
            }
            if not reply.tool_calls:
                self.add_assistant_message(reply.content)
                self.client.log.write(**base_event)
                return reply.content

            api_tool_calls = [
                {
                    "id": call["id"],
                    "type": "function",
                    "function": {"name": call["name"], "arguments": json.dumps(call["arguments"])},
                }
                for call in reply.tool_calls
            ]
            self.add_assistant_message(reply.content or None, tool_calls=api_tool_calls)
            self.client.log.write(**base_event, tool_calls=reply.tool_calls)
            for call in reply.tool_calls:
                function = self.functions.get(call["name"])
                if function is None:
                    raise ValueError(f"Tool is not registered: {call['name']}")
                executed_arguments = dict(call["arguments"])
                for parameter in inspect.signature(function).parameters.values():
                    value = executed_arguments.get(parameter.name)
                    if value is None:
                        continue
                    if parameter.annotation is int and not isinstance(value, int):
                        if isinstance(value, bool):
                            raise ValueError(f"Tool argument {parameter.name!r} must be an integer.")
                        executed_arguments[parameter.name] = int(value)
                result = sanitize_for_storage(function(**executed_arguments))
                raw_result = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, default=str)
                result_text = wrap_untrusted(raw_result, f"tool {call['name']}")
                self.add_tool_message(result_text, tool_call_id=call["id"], name=call["name"])
                self.client.log.write(
                    conversation_id=self.id,
                    turn=self.turn,
                    role="tool",
                    tool_call_id=call["id"],
                    name=call["name"],
                    arguments=executed_arguments,
                    content=result_text,
                )
        raise RuntimeError("The model kept requesting tools without producing a final answer.")


def tool_spec(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    """Build an OpenAI-compatible function tool definition."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }
