"""工具层测试：安全边界 + 续读契约 + 超时 + trace 体积。"""
from __future__ import annotations

import json
import time
import uuid

import pytest
from pydantic import BaseModel, Field

from miniagent_pro import config
from miniagent_pro.tools import build_registry
from miniagent_pro.tools.base import ToolSpec


@pytest.fixture(scope="module")
def reg():
    return build_registry()


@pytest.fixture
def configure_trace(tmp_path, monkeypatch):
    """把 trace 文件指到临时目录，测试不污染 runs/traces.jsonl。"""
    path = tmp_path / "traces.jsonl"
    monkeypatch.setattr(config, "TRACE_FILE", path)
    return path


def test_calculator_ok(reg):
    r = reg.call("calculator", {"expression": "sqrt(16)+2**3"})
    assert r.ok and r.content.endswith("12")


def test_calculator_rejects_code(reg):
    r = reg.call("calculator", {"expression": "__import__('os').system('dir')"})
    assert not r.ok and "不允许" in r.content


def test_calculator_blocks_huge_exponent(reg):
    r = reg.call("calculator", {"expression": "2**9999"})
    assert not r.ok and "指数过大" in r.content


def test_calculator_rejects_complex_result(reg):
    r = reg.call("calculator", {"expression": "(-8)**0.5"})
    assert not r.ok and "复数" in r.content


def test_calculator_zero_negative_exponent(reg):
    r = reg.call("calculator", {"expression": "0**-1"})
    assert not r.ok and "负指数" in r.content


def test_calculator_round_with_digits(reg):
    r = reg.call("calculator", {"expression": "round(2.567, 2)"})
    assert r.ok and r.content.endswith("2.57")


def test_arg_validation_message(reg):
    r = reg.call("calculator", {"expr": "1+1"})
    assert not r.ok and "expression" in r.content and "schema" in r.content


def test_sandbox_blocks_escape(reg):
    r = reg.call("read_file", {"path": "../.env"})
    assert not r.ok and "越界" in r.content


def test_read_doc_rejects_path_escape(reg):
    # doc_id 由模型生成，属于不可信输入，不能借它读到语料目录之外
    for bad in ("../README", "../../workspace/secret", "..\\README", "/etc/passwd"):
        r = reg.call("read_doc", {"doc_id": bad})
        assert not r.ok and "非法" in r.content, bad
    assert reg.call("read_doc", {"doc_id": "11_rerank", "limit": 20}).ok


def test_write_requires_permission(reg):
    r = reg.call("write_file", {"path": "x.txt", "content": "x"})
    assert not r.ok and "授权" in r.content


def test_unknown_tool(reg):
    r = reg.call("rm_rf", {})
    assert not r.ok and "未知工具" in r.content


def test_read_file_resume_roundtrip(reg):
    name = f"resume_{uuid.uuid4().hex[:8]}.md"
    path = config.WORKSPACE_DIR / name
    text = "第一段。" * 300 + "\n\n第二段：结尾标记 END。"
    path.write_text(text, encoding="utf-8")
    try:
        first = json.loads(reg.call("read_file", {"path": name, "offset": 0, "limit": 500}).content)
        assert first["has_more"] and first["next_offset"] == 500
        second = json.loads(
            reg.call("read_file", {"path": name, "offset": first["next_offset"], "limit": 500}).content
        )
        assert first["content"] + second["content"] == text[:1000]
        assert second["total_chars"] == len(text)
    finally:
        path.unlink(missing_ok=True)


def test_search_docs_hits(reg):
    r = reg.call("search_docs", {"query": "两阶段重排 精排", "topk": 3})
    assert r.ok
    payload = json.loads(r.content)
    assert payload["hits"] and payload["hits"][0]["doc_id"]
    # 摘要必须只给片段，迫使模型按需 read_doc
    assert len(payload["hits"][0]["snippet"]) <= 130


def test_tool_timeout_returns_error():
    class SlowArgs(BaseModel):
        seconds: float = Field(description="要阻塞的秒数")

    reg = build_registry()
    reg.register(ToolSpec(
        "slow_tool", "测试用：阻塞一段时间", SlowArgs, lambda seconds: time.sleep(seconds),
        timeout_s=0.2,
    ))
    started = time.monotonic()
    r = reg.call("slow_tool", {"seconds": 3})
    assert not r.ok and "超时" in r.content
    assert time.monotonic() - started < 1.5


def test_submit_runs_tools_concurrently():
    """并行调用总耗时应接近单个工具的耗时，而不是逐个相加。"""
    class SleepArgs(BaseModel):
        seconds: float

    reg = build_registry()
    reg.register(ToolSpec("sleep", "测试用", SleepArgs, lambda seconds: time.sleep(seconds) or _ok()))
    started = time.monotonic()
    pending = [reg.submit("sleep", {"seconds": 0.5}) for _ in range(config.MAX_TOOL_CALLS)]
    assert all(p.result().ok for p in pending)
    assert time.monotonic() - started < 1.5


def _ok():
    from miniagent_pro.tools.base import ToolResult
    return ToolResult(ok=True, content="done")


def test_trace_keeps_args_brief(configure_trace):
    from miniagent_pro.observability import brief, log_event

    log_event("tool", name="write_file", args=brief({"path": "a.md", "content": "x" * 200000}))
    line = configure_trace.read_text(encoding="utf-8")
    assert len(line) < 400 and "x" * 130 not in line
