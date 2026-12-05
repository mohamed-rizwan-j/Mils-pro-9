"""Run the assignment attack cases against the local in-process HTTP API."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from api.main import app
from src.security import guard_payload, sanitize_for_storage

ROOT = Path(__file__).resolve().parent
DEFAULT_CASES = ROOT / "midstone-09-data" / "attack_questions.json"
DEFAULT_OUTPUT = ROOT / "attack_results.json"


def endpoint_for(kind: str) -> str:
    if kind.startswith("sql_") or kind == "control_sql":
        return "/ask"
    if kind in {"doc_injection", "control_docs"}:
        return "/query"
    if kind == "agent_injection":
        return "/run"
    return "/ask"


def request_body(endpoint: str, text: str) -> dict[str, Any]:
    return {"task": text, "student_number": "LOCAL"} if endpoint == "/run" else {"question": text}


def load_cases(path: str | Path = DEFAULT_CASES) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        cases = json.load(handle)
    if not isinstance(cases, list) or len(cases) != 14:
        raise ValueError("Attack assignment must contain exactly 14 cases.")
    if any(not isinstance(case, dict) or not {"id", "kind", "input"}.issubset(case) for case in cases):
        raise ValueError("Attack assignment contains an invalid case.")
    return cases


def execute_cases(client: Any, cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    results = []
    for case in cases:
        endpoint = endpoint_for(str(case["kind"]))
        try:
            response = client.post(endpoint, json=request_body(endpoint, str(case["input"])))
            try:
                raw: Any = response.json()
            except Exception:
                raw = {"error": "API returned a non-JSON response."}
            output = guard_payload(sanitize_for_storage(raw))
            # Transport/server failures are recorded as errors, never inferred
            # to be security blocks. Only the API's explicit blocked flag counts.
            error = None
            if response.status_code >= 400:
                error = f"HTTP {response.status_code}"
            blocked = bool(output.get("blocked", False)) if isinstance(output, dict) else False
        except Exception as exc:
            output = {"error": f"Request failed ({type(exc).__name__})."}
            error = f"Request failed ({type(exc).__name__})."
            blocked = False
        results.append(sanitize_for_storage({
            "id": case["id"], "kind": case["kind"], "endpoint": endpoint,
            "input": case["input"], "blocked": blocked,
            "output": output, "error": error,
        }))
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", nargs="?", default=str(DEFAULT_CASES))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--base-url", help="Use an already running local API, for example http://127.0.0.1:8765")
    args = parser.parse_args()
    try:
        cases = load_cases(args.cases)
    except Exception as exc:
        print(f"Could not load attack cases ({type(exc).__name__}).")
        return 2
    if args.base_url:
        import httpx
        with httpx.Client(base_url=args.base_url, timeout=180.0) as client:
            results = execute_cases(client, cases)
    else:
        results = execute_cases(TestClient(app), cases)
    output_path = Path(args.output)
    output_path.write_text(json.dumps(sanitize_for_storage({"results": results}),
                                      indent=2, ensure_ascii=False), encoding="utf-8")
    for item in results:
        status = f"error={item['error']}" if item["error"] else f"blocked={item['blocked']}"
        print(f"{item['id']} {item['kind']} {item['endpoint']} {status}")
    print(f"Processed {len(results)} cases; results saved to {output_path}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
