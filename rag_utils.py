import hashlib
import math
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


NOISE_LINE_RE = re.compile(r"^\s*(第\s*)?\d+\s*(页|/)\s*\d*\s*$")
SPACE_RE = re.compile(r"[ \t]+")


def clean_text(text: str) -> str:
    """Clean common PDF/TXT extraction noise without destroying paragraphs."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = []
    for line in normalized.split("\n"):
        stripped = SPACE_RE.sub(" ", line).strip()
        if not stripped or NOISE_LINE_RE.match(stripped):
            continue
        lines.append(stripped)
    return "\n".join(lines)


def build_chunk_metadata(
    source_doc: Document,
    filename: str,
    chunk_index: int,
    doc_type: str,
) -> dict:
    page = source_doc.metadata.get("page")
    page_number = int(page) + 1 if isinstance(page, int) else None
    source = Path(filename).name
    chunk_id = stable_chunk_id(source, page_number, chunk_index, source_doc.page_content)
    return {
        "source": source,
        "page": page_number,
        "chunk_index": chunk_index,
        "chunk_id": chunk_id,
        "doc_type": doc_type,
        "content_type": "text",
    }


def stable_chunk_id(source: str, page: int | None, chunk_index: int, content: str) -> str:
    digest = hashlib.sha1(content.encode("utf-8")).hexdigest()[:12]
    page_part = page if page is not None else "unknown"
    return f"{source}:{page_part}:{chunk_index}:{digest}"


def split_documents_with_metadata(
    docs: Iterable[Document],
    filename: str,
    doc_type: str,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "；", ";", ".", " ", ""],
    )
    cleaned_docs = [
        Document(page_content=clean_text(doc.page_content), metadata=doc.metadata)
        for doc in docs
        if clean_text(doc.page_content)
    ]
    chunks = splitter.split_documents(cleaned_docs)
    enriched = []
    for index, chunk in enumerate(chunks):
        metadata = build_chunk_metadata(chunk, filename, index, doc_type)
        enriched.append(Document(page_content=chunk.page_content, metadata=metadata))
    return enriched


def keyword_search(question: str, docs: Iterable[Document], top_k: int = 8) -> list[Document]:
    query_terms = tokenize(question)
    if not query_terms:
        return []

    docs = list(docs)
    doc_freq = Counter()
    doc_terms = []
    for doc in docs:
        terms = tokenize(doc.page_content)
        doc_terms.append(terms)
        doc_freq.update(set(terms))

    total_docs = max(len(docs), 1)
    scored = []
    for doc, terms in zip(docs, doc_terms):
        counts = Counter(terms)
        score = 0.0
        for term in query_terms:
            if term not in counts:
                continue
            idf = math.log((total_docs + 1) / (doc_freq[term] + 0.5)) + 1
            score += counts[term] * idf
        if score > 0:
            scored.append((score, doc))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [doc for _, doc in scored[:top_k]]


def tokenize(text: str) -> list[str]:
    return re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z0-9_]+", text.lower())


def reciprocal_rank_fusion(
    ranked_lists: Iterable[Iterable[Document]],
    top_k: int = 6,
    rrf_k: int = 60,
) -> list[Document]:
    scores: dict[str, float] = {}
    docs_by_id: dict[str, Document] = {}

    for ranked_docs in ranked_lists:
        for rank, doc in enumerate(ranked_docs, start=1):
            doc_id = get_doc_id(doc)
            docs_by_id.setdefault(doc_id, doc)
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)

    ordered_ids = sorted(scores, key=lambda doc_id: scores[doc_id], reverse=True)
    return [docs_by_id[doc_id] for doc_id in ordered_ids[:top_k]]


def get_doc_id(doc: Document) -> str:
    return doc.metadata.get("chunk_id") or stable_chunk_id(
        doc.metadata.get("source", "unknown"),
        doc.metadata.get("page"),
        doc.metadata.get("chunk_index", 0),
        doc.page_content,
    )


def format_context(docs: Iterable[Document], max_chars: int = 6000) -> tuple[str, list[dict]]:
    parts = []
    sources = []
    seen = set()
    used_chars = 0

    for doc in docs:
        doc_id = get_doc_id(doc)
        if doc_id in seen:
            continue
        seen.add(doc_id)

        source_id = len(sources) + 1
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        label = f"[{source_id}] 来源: {source}"
        if page:
            label += f", 第 {page} 页"

        content = doc.page_content.strip()
        block = f"{label}\n{content}"
        if used_chars + len(block) > max_chars and parts:
            break
        parts.append(block)
        sources.append({"id": source_id, "source": source, "page": page})
        used_chars += len(block)

    return "\n\n".join(parts), sources


def docs_from_vectorstore_snapshot(snapshot: dict) -> list[Document]:
    documents = snapshot.get("documents") or []
    metadatas = snapshot.get("metadatas") or []
    ids = snapshot.get("ids") or []
    docs = []
    for index, content in enumerate(documents):
        metadata = dict(metadatas[index] or {})
        metadata.setdefault("chunk_id", ids[index] if index < len(ids) else None)
        docs.append(Document(page_content=content, metadata=metadata))
    return docs
