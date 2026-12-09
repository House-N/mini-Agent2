"""结构化可观测：一行一事件的 JSONL trace。

为什么不用 print：线上排障要按 trace_id / thread_id 聚合，要看每步耗时与 token。
JSONL 可以直接 grep / jq，也能被 ELK、Loki 采集，不必上重观测平台。
"""
from __future__ import annotations

import json
import time
import uuid
from contextlib import contextmanager
from typing import Iterator

from . import config


def new_trace_id() -> str:
    return uuid.uuid4().hex[:12]


def brief(value: object, limit: int = 120) -> object:
    """把工具参数压到适合落日志的体积。

    write_file 的 content 可以有几十万字符，原样写进 trace 会让日志比业务数据还大。
    这里只截断字符串，保留结构（工具名、路径、offset），排障够用。
    """
    if isinstance(value, str):
        return value if len(value) <= limit else value[:limit] + f"...(+{len(value) - limit})"
    if isinstance(value, dict):
        return {k: brief(v, limit) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [brief(v, limit) for v in value]
    return value


def log_event(event: str, **fields: object) -> None:
    record = {"ts": round(time.time(), 3), "event": event, **fields}
    config.TRACE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with config.TRACE_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


@contextmanager
def timer() -> Iterator[dict]:
    """用法：with timer() as t: ...; print(t['ms'])"""
    box = {"ms": 0.0}
    t0 = time.perf_counter()
    try:
        yield box
    finally:
        box["ms"] = round((time.perf_counter() - t0) * 1000, 2)
