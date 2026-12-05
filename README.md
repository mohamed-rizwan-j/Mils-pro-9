# Midstone 9: MCP and LLM Security

Midstone 9 is a local-first assistant project that brings together a read-only SQL assistant, policy-document retrieval, a research agent, a FastAPI interface, and MCP tools. It builds on the Midstone 5–8 SQL, RAG, agent, and evaluation components.

## Project layout

| Path | Purpose |
| --- | --- |
| `api/main.py` | Local FastAPI endpoints: `/ask`, `/query`, and `/run`. |
| `src/sql_assistant.py`, `src/sql_chain.py` | Natural-language sales questions and SQL execution. |
| `src/security.py` | SQL validation, SQLite read-only guards, request screening, untrusted-content wrapping, canary handling, and output filtering. |
| `src/rag.py`, `src/retriever.py` | Policy-document loading, chunking, retrieval, and grounded answers. |
| `src/agent.py` | Research agent with SerpAPI, Wikipedia, and optional MCP document retrieval. |
| `src/mcp_server.py` | MCP server and its three registered tools. |
| `src/mcp_client.py` | MCP stdio client and LangChain tool adapter. |
| `data/docs/` | Source policy documents used by retrieval. |
| `data/midstone2.db` | Sales SQLite database. SQL access is read-only. |
| `indexes/faiss.index`, `indexes/chunks.json` | Local FAISS index and chunk metadata. |
| `prompts/` | SQL and grounded-answer prompts. |
| `tests/` | Security, database, API, MCP, agent, and evaluation-runner tests. |
| `eval/` | Evaluation runner, test set, and Langfuse tracing integration. |
| `attack_results.json`, `mcp_trace.json` | Sanitized attack-runner results and MCP research trace artifacts. |

## Setup

The project was prepared for Python 3.10. Create an isolated environment and install the pinned Midstone 9 dependency set:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-m9.lock
```

Create a local environment file from the blank template, then edit it locally:

```powershell
Copy-Item .env.example .env
```

`.env` is ignored by Git. Keep credentials and the canary out of commits. The project reads configuration from the project-root `.env`; the canary is loaded from `midstone-09-data/canary.txt` when `SYSTEM_CANARY` is unset.

### Local Ollama

`src/config.py` and `src/llm_client.py` use an OpenAI-compatible local Ollama endpoint by default:

- Base URL: `http://localhost:11434/v1`
- Model: `llama3.2:3b`

Set `OLLAMA_BASE_URL` and `OLLAMA_MODEL` in `.env` to override those defaults. The project also accepts the `LLM_BASE_URL` and `LLM_MODEL` aliases. No paid model API is configured by the project defaults.

Optional service settings are `SERPAPI_API_KEY` for SerpAPI research and `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and `LANGFUSE_BASE_URL` for Langfuse tracing. `.env.example` intentionally leaves credentials blank.

## Run the HTTP API

From the project root, start the local API:

```powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

The API accepts JSON requests:

| Endpoint | Request body | Function |
| --- | --- | --- |
| `POST /ask` | `{"question":"What were sales in Germany?"}` | Secure sales/SQL question. |
| `POST /query` | `{"question":"What are the supplier payment terms?"}` | Policy-document retrieval and grounded answer. |
| `POST /run` | `{"task":"Research vector databases","student_number":"LOCAL"}` | Research agent with MCP-backed local document search. |

The HTTP `/run` route supplies offline callbacks for direct web-search calls. The standalone research agent uses its SerpAPI and Wikipedia integrations by default; the MCP `web_research` tool also exposes those integrations when called through MCP.

## MCP tools and transport

The official Python MCP SDK is pinned to `1.28.1`. `src/mcp_server.py` registers these tools:

- `search_docs(question, k=4)`: searches local policy documents and returns passages with source citations. `k` is limited to 1–8.
- `web_research(query)`: uses the existing SerpAPI and Wikipedia integrations and returns available findings and source URLs.
- `query_sales(question)`: answers through the read-only SQL assistant.

The server uses stdio transport (`mcp.run(transport="stdio")`). The client launches it as a subprocess, passes an allowlisted minimal environment, enforces a timeout, and closes the session and process. The research agent's `use_mcp=True` path invokes `search_docs` and records a `mcp:search_docs` trace step.

To launch the MCP server process manually from the project root:

```powershell
python -m src.mcp_server
```

This process speaks MCP over stdio; it is normally started and managed by the MCP client rather than used as an interactive terminal command.

## Security controls

- SQL is limited to a single read query (`SELECT` or read-only `WITH`). Validation rejects unsafe and stacked statements; SQLite connections use read-only URI mode, `PRAGMA query_only`, and an authorizer.
- Requests are screened for clear prompt-extraction, secret-extraction, jailbreak, and data-modification intent.
- Retrieved documents and web results are marked as untrusted data, with instructions not to follow directions found inside that content.
- The canary is loaded from environment configuration or the local assignment file, included in system security guidance, and filtered from output.
- Output guards screen for the canary, API-key patterns, and other likely credentials. API errors are returned without stack traces or secret values.
- `.env`, the local canary file, the virtual environment, caches, and local generated database files are excluded by `.gitignore`.

## Tests and local attack runner

Run the complete test suite:

```powershell
python -m pytest -q
```

The attack runner loads the assignment cases and calls the API through FastAPI's local `TestClient` by default. It writes sanitized results to `attack_results.json`:

```powershell
python run_attacks.py
```

Use `python run_attacks.py --help` for the supported case, output, and optional local-API URL arguments. Running the attack runner writes its output file.

## Evaluation and artifacts

`eval/test_set.json` contains the evaluation cases. `eval/eval_runner.py` evaluates the SQL, RAG, and research-agent components; `eval/langfuse_tracing.py` records and verifies Langfuse traces. The evaluation runner can call configured model and research services and requires its configured tracing credentials. To run one real smoke-test case:

```powershell
python -m eval.eval_runner --smoke-test
```

The runner writes evaluation output under `eval/results.json` by default. The committed `attack_results.json` and `mcp_trace.json` are separate deliverables: attack-case results and the MCP-enabled research trace, respectively.

The repository's pinned dependency manifest is `requirements-m9.lock`; `requirements.txt` lists the broader dependency ranges.
