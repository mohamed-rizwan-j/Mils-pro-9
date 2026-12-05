"""Semantic retrieval over table definitions in the supplied data dictionary."""
from __future__ import annotations

import re
from pathlib import Path

from src.rag import embed

ROOT = Path(__file__).resolve().parent.parent
DICTIONARY = ROOT / "data" / "raw" / "data_dictionary.md"
CHROMA_DIR = ROOT / "indexes" / "schema_chroma"
COLLECTION_NAME = "schema"


def table_descriptions(path: str | Path = DICTIONARY) -> dict[str, str]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Data dictionary not found: {source}")
    text = source.read_text(encoding="utf-8")
    tables: dict[str, str] = {}
    for match in re.finditer(r"^##\s+([\w]+)\s*$([\s\S]*?)(?=^##\s+|\Z)", text, re.M):
        name, body = match.group(1), match.group(2)
        columns = re.findall(r"^\|\s*`?([\w]+)`?\s*\|\s*([^|\n]+?)\s*\|\s*$", body, re.M)
        if columns:
            tables[name] = f"Table {name}. Columns: " + "; ".join(f"{col}: {desc.strip()}" for col, desc in columns)
    if not tables:
        raise ValueError(f"No table/column descriptions found in {source}")
    return tables


class _Embedder:
    def __call__(self, input):
        return embed(list(input)).tolist()

    def name(self):
        return "minilm"

    def embed_query(self, input):
        return self(input)

    def embed_documents(self, input):
        return self(input)

    def is_legacy(self):
        return False


def build_schema_index(path: str | Path = DICTIONARY) -> int:
    import chromadb
    tables = table_descriptions(path)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    # Recreate this dedicated collection so dictionary edits cannot leave stale entries.
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION_NAME, embedding_function=_Embedder(),
                                         metadata={"hnsw:space": "cosine"})
    collection.add(ids=list(tables), documents=list(tables.values()))
    return collection.count()


def retrieve_tables(question: str, top_k: int = 4) -> list[str]:
    if not question.strip() or top_k <= 0:
        return []
    import chromadb
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        collection = client.get_collection(COLLECTION_NAME, embedding_function=_Embedder())
    except Exception:
        build_schema_index()
        collection = client.get_collection(COLLECTION_NAME, embedding_function=_Embedder())
    count = collection.count()
    if not count:
        return []
    result = collection.query(query_texts=[question], n_results=min(int(top_k), 4, count))
    names = result.get("ids", [[]])[0] or []
    return list(dict.fromkeys(names))[:4]
