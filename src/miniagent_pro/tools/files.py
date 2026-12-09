"""文件工具：路径沙箱 + 分片读取（真续读）。

沙箱的意义：模型可以自由拼路径，但 `../../.ssh/id_rsa` 这类越界必须被拦。
读取分段的意义：一次返回全文会撑爆上下文，而只截断不给续读入口，
模型就只能猜——所以这里把 total / offset / next_offset 一起返回。
"""
from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field

from .. import config
from .base import Risk, ToolResult, ToolSpec

MAX_FILE_BYTES = 200_000


def _safe_path(rel: str) -> Path:
    raw = (config.WORKSPACE_DIR / rel).resolve()
    if not raw.is_relative_to(config.WORKSPACE_DIR):
        raise ValueError(f"路径越界，只允许访问 workspace/ 内部: {rel}")
    return raw


class ListArgs(BaseModel):
    path: str = Field(default=".", description="workspace 内的相对目录，默认根目录")


class ReadArgs(BaseModel):
    path: str = Field(description="workspace 内的相对文件路径")
    offset: int = Field(default=0, ge=0, description="从第几个字符开始读")
    limit: int = Field(default=config.READ_DEFAULT_LIMIT, ge=1, le=20000,
                       description="本次最多返回多少字符")


class WriteArgs(BaseModel):
    path: str = Field(description="workspace 内的相对文件路径")
    content: str = Field(description="要写入的完整文本")


def _list_files(path: str = ".") -> ToolResult:
    root = _safe_path(path)
    if not root.exists():
        return ToolResult.error(f"目录不存在: {path}")
    if not root.is_dir():
        return ToolResult.error(f"不是目录: {path}")
    rows = []
    for p in sorted(root.iterdir())[:100]:
        size = p.stat().st_size if p.is_file() else 0
        rows.append(f"{'[d]' if p.is_dir() else '[f]'} {p.name} ({size}B)")
    body = "\n".join(rows) or "(空目录)"
    return ToolResult(ok=True, content=body, meta={"structured": True, "count": len(rows)})


def _read_file(path: str, offset: int = 0, limit: int = config.READ_DEFAULT_LIMIT) -> ToolResult:
    target = _safe_path(path)
    if not target.exists():
        return ToolResult.error(f"文件不存在: {path}。可先用 list_files 查看目录")
    if not target.is_file():
        return ToolResult.error(f"不是文件: {path}")
    if target.stat().st_size > MAX_FILE_BYTES:
        return ToolResult.error(f"文件过大（>{MAX_FILE_BYTES} 字节），拒绝读取")

    text = target.read_text(encoding="utf-8", errors="replace")
    total = len(text)
    offset = min(offset, total)
    chunk = text[offset: offset + limit]
    has_more = offset + len(chunk) < total
    payload = {
        "path": path,
        "total_chars": total,
        "offset": offset,
        "returned_chars": len(chunk),
        "has_more": has_more,
        "next_offset": offset + len(chunk) if has_more else None,
    }
    if has_more:
        payload["hint"] = f"内容未读完，用 offset={offset + len(chunk)} 继续读取剩余部分"
    payload["content"] = chunk
    return ToolResult(
        ok=True,
        content=json.dumps(payload, ensure_ascii=False),
        meta={"structured": True, "has_more": has_more, "total_chars": total},
    )


def _write_file(path: str, content: str) -> ToolResult:
    target = _safe_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if len(content) > MAX_FILE_BYTES:
        return ToolResult.error(f"写入内容过大（>{MAX_FILE_BYTES} 字节）")
    target.write_text(content, encoding="utf-8")
    return ToolResult(ok=True, content=f"已写入 {path}（{len(content)} 字符）",
                      meta={"structured": True, "path": path})


def file_specs() -> list[ToolSpec]:
    return [
        ToolSpec("list_files", "列出 workspace 目录下的文件与子目录",
                 ListArgs, lambda path=".": _list_files(path), tags=("fs", "read")),
        ToolSpec("read_file", "分片读取 workspace 内的文本文件；返回 total/next_offset，未读完可用 offset 续读",
                 ReadArgs, lambda path, offset=0, limit=config.READ_DEFAULT_LIMIT: _read_file(path, offset, limit),
                 tags=("fs", "read")),
        ToolSpec("write_file", "把文本写入 workspace 内的文件（有副作用，需授权）",
                 WriteArgs, lambda path, content: _write_file(path, content),
                 risk=Risk.WRITE, tags=("fs", "write")),
    ]
