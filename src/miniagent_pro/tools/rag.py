"""知识库检索工具：BM25 + 两段式读取。

为什么检索只返回摘要而不是全文：
- 全文塞进上下文会挤掉推理空间，还会带进无关段落；
- 先给 doc_id + 摘要让模型判断"要不要读、读哪篇"，再按需 read_doc，
  这是工业检索系统的常规两段式，也天然形成"信息不完整→下一步补齐"的闭环。
"""
from __future__ import annotations

import json
import math
import re
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

warnings.filterwarnings("ignore", message="pkg_resources is deprecated*")
import jieba  # noqa: E402  —— 必须在 warnings 过滤之后导入
jieba.setLogLevel(60)  # 关掉词典加载日志，避免污染 CLI 输出
from pydantic import BaseModel, Field

from .. import config
from .base import ToolResult, ToolSpec


@dataclass
class Chunk:
    doc_id: str
    title: str
    text: str


# 语料文件名：数字、字母、下划线，例如 11_rerank
_DOC_ID_RE = re.compile(r"[A-Za-z0-9_-]+")


def tokenize(text: str) -> list[str]:
    text = text.lower()
    words = re.findall(r"[a-z0-9_]+", text)
    words.extend(w.strip() for w in jieba.lcut_for_search(text) if w.strip())
    return words


def _split_doc(doc_id: str, title: str, text: str, target: int = 600) -> list[Chunk]:
    """按空行分段，再贪心合并到目标长度；超长段直接硬切。"""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[Chunk] = []
    buf: list[str] = []
    size = 0
    for p in paras:
        if len(p) > target * 2:
            if buf:
                chunks.append(Chunk(doc_id, title, "\n\n".join(buf)))
                buf, size = [], 0
            for i in range(0, len(p), target):
                chunks.append(Chunk(doc_id, title, p[i:i + target]))
            continue
        if size + len(p) > target and buf:
            chunks.append(Chunk(doc_id, title, "\n\n".join(buf)))
            buf, size = [], 0
        buf.append(p)
        size += len(p)
    if buf:
        chunks.append(Chunk(doc_id, title, "\n\n".join(buf)))
    return chunks


def load_chunks() -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(config.CORPUS_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8", errors="replace")
        first = text.strip().splitlines()[0] if text.strip() else path.stem
        title = first.lstrip("# ").strip() or path.stem
        chunks.extend(_split_doc(path.stem, title, text))
    return chunks


class BM25:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [tokenize(c.text) for c in chunks]
        self.n = len(self.docs)
        self.avgdl = sum(len(d) for d in self.docs) / max(self.n, 1)
        df: Counter[str] = Counter()
        for d in self.docs:
            df.update(set(d))
        self.idf = {
            t: math.log(1 + (self.n - f + 0.5) / (f + 0.5)) for t, f in df.items()
        }
        self.tf = [Counter(d) for d in self.docs]

    def search(self, query: str, topk: int = 4) -> list[tuple[float, Chunk]]:
        q = tokenize(query)
        scored: list[tuple[float, Chunk]] = []
        for i, chunk in enumerate(self.chunks):
            score = 0.0
            dl = len(self.docs[i])
            for term in q:
                f = self.tf[i].get(term, 0)
                if not f:
                    continue
                score += self.idf.get(term, 0.0) * f * (self.k1 + 1) / (
                    f + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                )
            if score > 0:
                scored.append((score, chunk))
        scored.sort(key=lambda x: -x[0])
        return scored[:topk]


_INDEX: BM25 | None = None


def _index() -> BM25:
    global _INDEX
    if _INDEX is None:
        _INDEX = BM25(load_chunks())
    return _INDEX


class SearchArgs(BaseModel):
    query: str = Field(description="检索关键词或问题，中文即可")
    topk: int = Field(default=config.RETRIEVE_TOPK, ge=1, le=10, description="返回条数")


class ReadDocArgs(BaseModel):
    doc_id: str = Field(description="search_docs 返回的 doc_id")
    offset: int = Field(default=0, ge=0, description="从第几个字符开始读")
    limit: int = Field(default=config.READ_DEFAULT_LIMIT, ge=1, le=20000)


def _search_docs(query: str, topk: int = config.RETRIEVE_TOPK) -> ToolResult:
    hits = _index().search(query, topk)
    if not hits:
        return ToolResult.error("检索无结果。请换更宽泛的关键词，或改用 list_files 浏览知识库")
    rows = []
    for score, c in hits:
        snippet = re.sub(r"\s+", " ", c.text)[:120]
        rows.append({"doc_id": c.doc_id, "title": c.title,
                     "score": round(score, 3), "snippet": snippet})
    return ToolResult(
        ok=True,
        content=json.dumps({"query": query, "hits": rows,
                            "hint": "snippet 只是摘要；需要原文请用 read_doc(doc_id) 读取"},
                           ensure_ascii=False),
        meta={"structured": True, "hits": len(rows)},
    )


def _safe_doc_path(doc_id: str) -> Path:
    """doc_id 只能是语料目录内的文件名，不能带路径。

    doc_id 由模型生成，等同于是不可信输入：`../../README` 这类值如果直接拼路径，
    就能读到知识库之外的任意 .md。这里先按白名单字符校验（不含 / \\ .），
    再确认解析后的路径仍落在语料目录内。
    """
    if not _DOC_ID_RE.fullmatch(doc_id):
        raise ValueError(f"doc_id 非法: {doc_id!r}，只能是 search_docs 返回的文件名，不允许路径")
    path = (config.CORPUS_DIR / f"{doc_id}.md").resolve()
    if not path.is_relative_to(config.CORPUS_DIR):
        raise ValueError(f"doc_id 越界: {doc_id!r}，只允许读取语料目录内的文档")
    return path


def _read_doc(doc_id: str, offset: int = 0, limit: int = config.READ_DEFAULT_LIMIT) -> ToolResult:
    try:
        path = _safe_doc_path(doc_id)
    except ValueError as e:
        return ToolResult.error(str(e))
    if not path.exists():
        return ToolResult.error(f"找不到文档 '{doc_id}'，doc_id 必须来自 search_docs 的返回")
    text = path.read_text(encoding="utf-8", errors="replace")
    total = len(text)
    offset = min(offset, total)
    chunk = text[offset: offset + limit]
    has_more = offset + len(chunk) < total
    payload = {
        "doc_id": doc_id, "total_chars": total, "offset": offset,
        "returned_chars": len(chunk), "has_more": has_more,
        "next_offset": offset + len(chunk) if has_more else None,
    }
    if has_more:
        payload["hint"] = f"未读完，用 offset={offset + len(chunk)} 继续读"
    payload["content"] = chunk
    return ToolResult(ok=True, content=json.dumps(payload, ensure_ascii=False),
                      meta={"structured": True, "has_more": has_more, "total_chars": total})


def rag_specs() -> list[ToolSpec]:
    return [
        ToolSpec("search_docs", "检索本地知识库（mini-GPT / RAG / Agent 技术笔记），返回 doc_id、摘要与相关度",
                 SearchArgs, lambda query, topk=config.RETRIEVE_TOPK: _search_docs(query, topk),
                 tags=("rag", "read")),
        ToolSpec("read_doc", "按 doc_id 读取知识库原文，支持 offset 分片续读",
                 ReadDocArgs, lambda doc_id, offset=0, limit=config.READ_DEFAULT_LIMIT: _read_doc(doc_id, offset, limit),
                 tags=("rag", "read")),
    ]
