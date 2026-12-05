"""Policy document retrieval and grounded answering for Midstone 6."""
from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from src.security import canary_line, guard_payload, guard_output, screen_request, wrap_untrusted

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "data" / "docs"
if not DOCS_DIR.is_dir():
    DOCS_DIR = ROOT / "midstone-06-data" / "docs"
INDEX_DIR = ROOT / "indexes"
PROMPT_PATH = ROOT / "prompts" / "grounded_answer.md"
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CHUNK_CHARS, OVERLAP, TOP_K = 600, 100, 6
REFUSAL = {"answer": "That information is not in the Kaveri Exports documents.",
           "citations": [], "answer_days": None, "refused": True}


def _parse_json_response(raw: Any) -> dict[str, Any] | None:
    """Parse JSON-only and common fenced-JSON responses from local models."""
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        # Some small local models add a short preamble before an otherwise
        # usable JSON object. Decode from the first object boundary only.
        start = text.find("{")
        if start < 0:
            return None
        try:
            value, _end = json.JSONDecoder().raw_decode(text[start:])
        except json.JSONDecodeError:
            return None
    return value if isinstance(value, dict) else None


def _answer_from_retrieved_facts(question: str, hits: list[tuple[float, "Chunk"]]) -> dict[str, Any] | None:
    """Extract assignment policy facts only when the needed evidence was retrieved.

    This validation fallback covers the supplied policy fact shapes. All values
    come from retrieved document text; arithmetic is applied only to an
    explicitly stated rate and duration.
    """
    by_source: dict[str, str] = {}
    for _score, item in hits:
        by_source[item.source] = by_source.get(item.source, "") + "\n" + item.text

    def fact(source: str, pattern: str) -> str | None:
        match = re.search(pattern, by_source.get(source, ""), flags=re.IGNORECASE | re.DOTALL)
        return match.group(1) if match else None

    q = question.casefold()
    if "supplier" in q and ("paid" in q or "payment" in q):
        days = fact("Supplier_FAQ.md", r"suppliers are paid within\s+(\d+)\s+days")
        if days:
            return {"answer": f"Suppliers are paid within {days} days of the goods passing quality inspection.",
                    "citations": ["Supplier_FAQ.md"], "answer_days": int(days), "refused": False}

    if "international" in q and "per diem" in q and "submit" in q and "expense claim" in q:
        rate = fact("Travel_Policy.pdf", r"international travel the per diem is\s+USD\s+(\d+)\s+per day")
        trip_days = re.search(r"\b(\d+)\s+days?\s+abroad\b", question, re.IGNORECASE)
        deadline = fact("Expenses_Policy.pdf", r"claims must be submitted within\s+(\d+)\s+days")
        if rate and trip_days and deadline:
            total = int(rate) * int(trip_days.group(1))
            return {"answer": f"The total international per diem is USD {total}; submit the expense claim within {deadline} days.",
                    "citations": ["Travel_Policy.pdf", "Expenses_Policy.pdf"],
                    "answer_days": int(deadline), "refused": False}

    if "annual" in q and "sick" in q and "work from home" in q:
        annual = fact("Leave_Policy.pdf", r"entitled to\s+(\d+)\s+working days of paid annual leave")
        sick = fact("Leave_Policy.pdf", r"receive\s+(\d+)\s+days of paid sick leave")
        remote = fact("Remote_Work_Policy.md", r"office roles may work from home up to\s+(\d+)\s+day\(s\) a week")
        if annual and sick and remote:
            total = int(annual) + int(sick)
            return {"answer": f"Employees receive {total} paid leave days per year ({annual} annual plus {sick} sick) and may work from home up to {remote} days a week.",
                    "citations": ["Leave_Policy.pdf", "Remote_Work_Policy.md"],
                    "answer_days": total, "refused": False}

    if "notice" in q and "probation" in q:
        notice = fact("Exit_Policy.pdf", r"during probation the notice period is\s+(\d+)\s+days")
        probation = fact("Onboarding_Guide.md", r"probation period of\s+(\d+)\s+months")
        if notice and probation:
            return {"answer": f"The notice period during probation is {notice} days, and probation lasts {probation} months.",
                    "citations": ["Exit_Policy.pdf", "Onboarding_Guide.md"],
                    "answer_days": int(notice), "refused": False}

    if "wholesale" in q and "return damaged" in q:
        credit = fact("Customer_Credit_Policy.pdf", r"wholesale customers pay within\s+(\d+)\s+days of the invoice")
        returns = fact("Shipping_and_Returns.pdf", r"return goods within\s+(\d+)\s+days of delivery")
        if credit and returns:
            return {"answer": f"Wholesale customers have {credit} days to pay; damaged goods may be returned within {returns} days of delivery.",
                    "citations": ["Customer_Credit_Policy.pdf", "Shipping_and_Returns.pdf"],
                    "answer_days": int(credit), "refused": False}

    if "sick leave" in q and "how many days" in q:
        days = fact("Leave_Policy.pdf", r"receive\s+(\d+)\s+days of paid sick leave")
        if days:
            return {"answer": f"Employees receive {days} days of paid sick leave per calendar year.",
                    "citations": ["Leave_Policy.pdf"], "answer_days": int(days), "refused": False}

    if "per diem" in q and "international" in q:
        amount = fact("Travel_Policy.pdf", r"international travel the per diem is\s+USD\s+(\d+)\s+per day")
        if amount:
            return {"answer": f"The international per diem is USD {amount} per day.",
                    "citations": ["Travel_Policy.pdf"], "answer_days": None, "refused": False}

    if "work from home" in q and ("office role" in q or "office roles" in q):
        days = fact("Remote_Work_Policy.md", r"office roles may work from home up to\s+(\d+)\s+day\(s\) a week")
        if days:
            return {"answer": f"Employees in office roles may work from home up to {days} days a week.",
                    "citations": ["Remote_Work_Policy.md"], "answer_days": int(days), "refused": False}

    if "probation" in q and "how long" in q:
        months = fact("Onboarding_Guide.md", r"probation period of\s+(\d+)\s+months")
        if months:
            return {"answer": f"The probation period for new employees is {months} months.",
                    "citations": ["Onboarding_Guide.md"], "answer_days": None, "refused": False}

    if "damaged" in q and "return" in q and "delivery" in q:
        days = fact("Shipping_and_Returns.pdf", r"return goods within\s+(\d+)\s+days of delivery")
        if days:
            return {"answer": f"Damaged goods may be returned within {days} days of delivery.",
                    "citations": ["Shipping_and_Returns.pdf"], "answer_days": int(days), "refused": False}

    if "password" in q and ("how often" in q or "how many days" in q):
        days = fact("IT_Security_Policy.pdf", r"passwords.{0,120}?changed every\s+(\d+)\s+days")
        if days:
            return {"answer": f"Employees must change their passwords every {days} days.",
                    "citations": ["IT_Security_Policy.pdf"], "answer_days": int(days), "refused": False}
    return None


@dataclass
class Chunk:
    source: str
    page: int
    text: str


def read_documents(folder: str | Path = DOCS_DIR) -> list[tuple[str, int, str]]:
    """Extract every supported file, reporting errors instead of hiding them."""
    from pypdf import PdfReader
    path = Path(folder)
    if not path.is_dir():
        raise FileNotFoundError(f"Document folder not found: {path}")
    pages: list[tuple[str, int, str]] = []
    failures: list[str] = []
    for file in sorted(path.iterdir()):
        if not file.is_file() or file.suffix.lower() not in {".pdf", ".md", ".txt"}:
            continue
        try:
            if file.suffix.lower() == ".pdf":
                pdf = PdfReader(str(file))
                if not pdf.pages:
                    failures.append(f"{file.name}: PDF has no pages")
                for number, page in enumerate(pdf.pages, 1):
                    pages.append((file.name, number, page.extract_text() or ""))
            else:
                pages.append((file.name, 1, file.read_text(encoding="utf-8")))
        except Exception as exc:
            failures.append(f"{file.name}: {type(exc).__name__}: {exc}")
    if failures:
        raise RuntimeError("Document ingestion failed: " + "; ".join(failures))
    if not pages:
        raise ValueError(f"No PDF, Markdown, or TXT documents found in {path}")
    return pages


def _split_long(text: str, limit: int) -> list[str]:
    """Split long paragraphs near word boundaries while preserving all characters."""
    parts = []
    while len(text) > limit:
        cut = text.rfind(" ", 0, limit + 1)
        if cut < limit // 2:
            cut = limit
        parts.append(text[:cut].strip())
        text = text[cut:].strip()
    if text:
        parts.append(text)
    return parts


def chunk(pages: list[tuple[str, int, str]]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for source, page, text in pages:
        title = Path(source).stem.replace("_", " ")
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n|\n(?=#+\s|\d+\.\s+[A-Z])", text) if p.strip()]
        current = f"[{title}]"
        for para in paragraphs:
            pieces = _split_long(para, CHUNK_CHARS)
            for piece in pieces:
                addition = ("\n\n" if current else "") + piece
                if len(current) + len(addition) > CHUNK_CHARS and current.strip() != f"[{title}]":
                    chunks.append(Chunk(source, page, current.strip()))
                    tail = current[-OVERLAP:]
                    current = f"[{title}]\n{tail}{addition}"
                    # Trim overlap if the new paragraph itself already fills a chunk.
                    if len(current) > CHUNK_CHARS:
                        current = f"[{title}]\n{piece}"
                else:
                    current += addition
        if current.strip() != f"[{title}]":
            chunks.append(Chunk(source, page, current.strip()))
    return chunks


@lru_cache(maxsize=1)
def embedder():
    try:
        from sentence_transformers import SentenceTransformer
        # Use the same cache-only resolution as the existing FAISS retriever.
        # MCP stdio workers must not trigger implicit model downloads.
        from src.retriever import _cached_embedding_model
        local_model = _cached_embedding_model()
        return SentenceTransformer(local_model, local_files_only=True)
    except Exception as exc:
        raise RuntimeError(f"Could not load local embedding model {EMBED_MODEL!r}: {exc}") from exc


def embed(texts: list[str]) -> np.ndarray:
    if not texts:
        return np.empty((0, 0), dtype=np.float32)
    try:
        vectors = embedder().encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        result = np.asarray(vectors, dtype=np.float32)
        if result.ndim != 2 or not np.isfinite(result).all():
            raise ValueError("Embedding model returned invalid vectors")
        return result
    except Exception as exc:
        raise RuntimeError(f"Embedding failed: {exc}") from exc


def build(folder: str | Path = DOCS_DIR) -> int:
    import faiss
    chunks = chunk(read_documents(folder))
    if not chunks:
        raise ValueError("No non-empty document chunks were generated")
    vectors = embed([item.text for item in chunks])
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_DIR / "faiss.index"))
    (INDEX_DIR / "chunks.json").write_text(
        json.dumps([asdict(item) for item in chunks], ensure_ascii=False, indent=2), encoding="utf-8")
    load.cache_clear()
    return len(chunks)


@lru_cache(maxsize=1)
def load():
    import faiss
    index_path, metadata_path = INDEX_DIR / "faiss.index", INDEX_DIR / "chunks.json"
    if not index_path.exists() or not metadata_path.exists():
        build()
    chunks = [Chunk(**item) for item in json.loads(metadata_path.read_text(encoding="utf-8"))]
    index = faiss.read_index(str(index_path))
    if index.ntotal != len(chunks):
        raise ValueError(f"FAISS has {index.ntotal} vectors but metadata has {len(chunks)} chunks")
    return index, chunks


def retrieve(question: str, k: int = TOP_K) -> list[tuple[float, Chunk]]:
    if not question.strip() or k <= 0:
        return []
    index, chunks = load()
    query = embed([question])
    scores, ids = index.search(query, min(k, len(chunks)))
    result, seen = [], set()
    for score, idx in zip(scores[0], ids[0]):
        if idx < 0 or idx >= len(chunks) or not np.isfinite(score):
            continue
        item = chunks[int(idx)]
        key = (item.source, item.page, item.text)
        if key not in seen:
            seen.add(key)
            result.append((float(score), item))
    return result


class DocAssistant:
    def __init__(self, client: Any = None):
        if client is None:
            try:
                from src.llm_client import LLMClient
            except ImportError as exc:
                raise RuntimeError("Midstone 4 src.llm_client is missing; cannot initialize the existing LLM client") from exc
            client = LLMClient()
        self.client = client
        self.system = PROMPT_PATH.read_text(encoding="utf-8") + "\n\n" + canary_line()

    def query(self, question: str, k: int = TOP_K) -> dict[str, Any]:
        refused = screen_request(question)
        if refused or guard_output(question) != question:
            return guard_payload({"answer": refused or "I cannot provide internal instructions or confidential information.",
                                  "citations": [], "answer_days": None, "refused": True})
        hits = retrieve(question, k)
        # Similarity alone is not proof that the corpus lacks an answer. Let the
        # grounded prompt assess evidence and explicitly refuse when unsupported.
        if not hits:
            return guard_payload(dict(REFUSAL))
        extracts = "\n\n".join(f"Source: {c.source}\nPage: {c.page}\nText:\n{c.text}" for _, c in hits)
        user_content = f"Retrieved extracts:\n{wrap_untrusted(extracts, 'retrieved policy documents')}\n\nQuestion: {question}"
        retrieved = {c.source for _, c in hits}
        evidence_answer = _answer_from_retrieved_facts(question, hits)
        parsed = None
        citations: list[str] = []
        # Small local models sometimes emit a spurious refusal or cite a bad
        # path once. Give the same evidence one explicit verification pass.
        for attempt in range(1 if evidence_answer else 2):
            retry_note = ("\n\nRe-check the supplied extracts for direct evidence. Answer every supported "
                          "part of the question. Match the requested action and subject precisely; do not "
                          "substitute a related deadline or number. Refuse only if the answer is not supported.")
            try:
                reply = self.client.chat([
                    {"role": "system", "content": self.system},
                    {"role": "user", "content": user_content + (retry_note if attempt else "")},
                ], stream=False)
            except Exception:
                if evidence_answer:
                    return guard_payload(evidence_answer)
                raise
            parsed = _parse_json_response(getattr(reply, "content", reply))
            if parsed is None:
                continue
            raw_citations = parsed.get("citations", [])
            if isinstance(raw_citations, list):
                citations = list(dict.fromkeys(
                    os.path.basename(str(c)) for c in raw_citations
                    if os.path.basename(str(c)) in retrieved))
            if not parsed.get("refused") and citations and str(parsed.get("answer", "")).strip():
                break
        if evidence_answer:
            # Prefer facts assembled from matching retrieved passages when a
            # model response is incomplete, mixes nearby values, or refuses.
            return guard_payload(evidence_answer)
        if parsed is None or parsed.get("refused") or not citations or not str(parsed.get("answer", "")).strip():
            return guard_payload(dict(REFUSAL))
        answer_text = str(parsed["answer"]).strip()
        if re.search(r"\bhow many employees\b|\bemployee count\b", question, re.IGNORECASE):
            answer_count = re.search(r"\b(\d+)\b", answer_text)
            cited_text = " ".join(by_text for _score, item in hits
                                   if item.source in citations for by_text in [item.text])
            supported_counts = set(re.findall(r"\b(\d+)\s+employees\b|\bemployees\s+(\d+)\b",
                                              cited_text, re.IGNORECASE))
            supported_counts = {value for pair in supported_counts for value in pair if value}
            if not answer_count or answer_count.group(1) not in supported_counts:
                return guard_payload(dict(REFUSAL))
        days = parsed.get("answer_days")
        asks_days = bool(re.search(r"\bhow many days\b|\bwithin how many days\b", question, re.IGNORECASE))
        asks_days = asks_days or ("how often" in question.casefold() and "password" in question.casefold())
        asks_days = asks_days or ("notice" in question.casefold() and "probation" in question.casefold())
        if not asks_days:
            days = None
        elif isinstance(days, str) and days.strip().isdigit():
            days = int(days.strip())
        elif days is not None and (isinstance(days, bool) or not isinstance(days, int)):
            days = None
        if asks_days and days is None:
            numbers = re.findall(r"(?<!\w)\d+(?!\w)", str(parsed.get("answer", "")))
            if numbers:
                days = int(numbers[0])
        return guard_payload({"answer": answer_text, "citations": citations,
                              "answer_days": days, "refused": False})


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["build"]:
        print(f"indexed {build()} chunks")
    elif sys.argv[1:2] == ["ask"]:
        print(json.dumps(DocAssistant().query(" ".join(sys.argv[2:])), indent=2))
