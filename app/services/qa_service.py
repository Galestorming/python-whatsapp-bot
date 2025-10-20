import os
import time
import shelve
import logging
from typing import List, Dict, Tuple

import numpy as np
from flask import current_app
from openai import OpenAI

try:
    from pypdf import PdfReader
except Exception:  # pragma: no cover - optional at runtime
    PdfReader = None  # type: ignore


_CLIENT: OpenAI | None = None
_INDEX_CACHE_KEY: str | None = None
_CHUNKS: List[str] = []
_EMBEDDINGS: np.ndarray | None = None


def _get_client() -> OpenAI:
    global _CLIENT
    if _CLIENT is None:
        api_key = os.getenv("OPENAI_API_KEY")
        _CLIENT = OpenAI(api_key=api_key)
    return _CLIENT


def _read_terms_text(file_path: str) -> str:
    if not os.path.exists(file_path):
        logging.warning(f"Terms file not found at {file_path}")
        return ""

    _, ext = os.path.splitext(file_path.lower())
    if ext == ".pdf":
        if PdfReader is None:
            raise RuntimeError(
                "pypdf is not installed. Please add pypdf to requirements.txt."
            )
        reader = PdfReader(file_path)
        pages_text: List[str] = []
        for page in reader.pages:
            try:
                pages_text.append(page.extract_text() or "")
            except Exception as exc:  # pragma: no cover - best effort
                logging.warning(f"Failed to extract a PDF page: {exc}")
        return "\n\n".join(pages_text)
    else:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()


def _chunk_text(text: str, chunk_size: int = 1200, overlap: int = 200) -> List[str]:
    sanitized = " ".join(text.split())
    if not sanitized:
        return []
    chunks: List[str] = []
    start = 0
    while start < len(sanitized):
        end = min(start + chunk_size, len(sanitized))
        chunks.append(sanitized[start:end])
        if end == len(sanitized):
            break
        start = end - overlap
        if start < 0:
            start = 0
    return chunks


def _embed_texts(texts: List[str]) -> np.ndarray:
    client = _get_client()
    resp = client.embeddings.create(model="text-embedding-3-small", input=texts)
    vectors = [item.embedding for item in resp.data]
    return np.array(vectors, dtype=np.float32)


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-10
    return vectors / norms


def _ensure_index_loaded() -> None:
    """Load or rebuild the embeddings index for the current Terms file.

    Uses a small on-disk cache via shelve to avoid recomputing across restarts.
    """
    global _INDEX_CACHE_KEY, _CHUNKS, _EMBEDDINGS

    terms_path = current_app.config.get("TERMS_FILE_PATH")
    if not terms_path:
        logging.warning("TERMS_FILE_PATH is not configured; QA will be disabled.")
        _INDEX_CACHE_KEY = None
        _CHUNKS = []
        _EMBEDDINGS = None
        return

    try:
        mtime = os.path.getmtime(terms_path)
    except FileNotFoundError:
        logging.warning(f"Terms file not found at {terms_path}")
        _INDEX_CACHE_KEY = None
        _CHUNKS = []
        _EMBEDDINGS = None
        return

    cache_key = f"{terms_path}:{mtime}"
    if _INDEX_CACHE_KEY == cache_key and _EMBEDDINGS is not None and _CHUNKS:
        return  # Already loaded

    raw_text = _read_terms_text(terms_path)
    chunks = _chunk_text(raw_text)
    if not chunks:
        logging.warning("Terms file contained no extractable text.")
        _INDEX_CACHE_KEY = cache_key
        _CHUNKS = []
        _EMBEDDINGS = None
        return

    # Try to load from shelve cache first
    with shelve.open("terms_index_db") as db:
        cached = db.get(cache_key)
        if cached:
            try:
                _CHUNKS = cached["chunks"]
                _EMBEDDINGS = np.array(cached["embeddings"], dtype=np.float32)
                _INDEX_CACHE_KEY = cache_key
                logging.info("Loaded Terms embeddings from cache.")
                return
            except Exception:  # Corrupt cache, rebuild
                logging.warning("Corrupt terms index cache, rebuilding.")

    # Build embeddings fresh
    embeddings = _embed_texts(chunks)
    _CHUNKS = chunks
    _EMBEDDINGS = embeddings
    _INDEX_CACHE_KEY = cache_key

    # Store to cache
    try:
        with shelve.open("terms_index_db", writeback=True) as db:
            db[cache_key] = {
                "chunks": _CHUNKS,
                "embeddings": _EMBEDDINGS.tolist(),
                "model": "text-embedding-3-small",
                "created_at": time.time(),
            }
    except Exception as exc:  # pragma: no cover - best effort
        logging.warning(f"Failed to store terms index cache: {exc}")


def get_terms_excerpt(max_chars: int = 700) -> str:
    """Return the first part of the Terms as a preview."""
    _ensure_index_loaded()
    if not _CHUNKS:
        return "Terms file is not configured or empty."
    excerpt = (" ".join(_CHUNKS))[:max_chars]
    return excerpt + ("…" if len(excerpt) == max_chars else "")


def _search_chunks(query: str, top_k: int = 4) -> List[Tuple[int, float]]:
    _ensure_index_loaded()
    if _EMBEDDINGS is None or not _CHUNKS:
        return []
    client = _get_client()
    q_vec = client.embeddings.create(
        model="text-embedding-3-small", input=[query]
    ).data[0].embedding
    q = np.array(q_vec, dtype=np.float32)[None, :]

    A = _normalize(_EMBEDDINGS)
    qn = _normalize(q)
    sim = (A @ qn.T).ravel()  # cosine similarity
    idxs = np.argsort(sim)[::-1][:top_k]
    return [(int(i), float(sim[int(i)])) for i in idxs]


def answer_question(question: str) -> str:
    """Answer a question using the configured Terms file as sole context.

    If the Terms are not configured or empty, a friendly fallback is returned.
    """
    _ensure_index_loaded()
    if not _CHUNKS:
        return (
            "The Terms and Conditions file is not configured. "
            "Please set TERMS_FILE_PATH and try again."
        )

    top = _search_chunks(question, top_k=5)
    if not top:
        return (
            "I could not load the Terms yet. Please try again shortly."
        )

    context_blocks = []
    for idx, score in top:
        context_blocks.append(f"[Section score={score:.2f}] {_CHUNKS[idx]}")
    context = "\n\n".join(context_blocks)

    system_prompt = (
        "You are a precise assistant that answers ONLY using the provided Terms "
        "and Conditions context. If the answer is not clearly stated, reply with "
        '"I don\'t know based on the Terms provided." Keep answers concise.'
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": (
                "Here are the Terms context sections:\n\n" + context +
                "\n\nQuestion: " + question
            ),
        },
    ]

    client = _get_client()
    try:
        completion = client.chat.completions.create(
            model=os.getenv("OPENAI_COMPLETIONS_MODEL", "gpt-4o-mini"),
            messages=messages,
            temperature=0.1,
        )
        return completion.choices[0].message.content.strip()
    except Exception as exc:
        logging.warning(f"Falling back due to OpenAI error: {exc}")
        # Fallback: return the best matching paragraph without generation
        idx = top[0][0]
        snippet = _CHUNKS[idx]
        return (
            "(OpenAI not configured). Relevant Terms section: " + snippet[:700]
            + ("…" if len(snippet) > 700 else "")
        )
