"""工具注册表：所有工具调用的唯一入口。

一次调用依次经过五道处理，任何一道都不允许把异常抛给主循环：
   存在性 → 参数校验 → 风险授权 → 超时执行 → 观测截断

call() 是同步入口；submit() 是非阻塞入口，返回 PendingTool，调用方先全部提交、
再逐个取结果，即可在同一个全局线程池上并行执行，不需要再套一层线程池。

超时的边界要说清楚：future.result(timeout) 只结束"等待"，正在运行的线程无法被
终止（Python 线程的限制）。所以超时的工具会继续占住一个 worker，直到它自己返回；
卡死的工具多了会把线程池占满，后续调用全部超时。真正的隔离要靠子进程或沙箱。
"""
from __future__ import annotations

import json
import time
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from .. import config
from .base import Risk, ToolResult, ToolSpec

# 按 MAX_PARALLEL 留一倍余量：超时只结束等待，卡住的线程会继续占住 worker
_POOL = ThreadPoolExecutor(
    max_workers=max(2 * config.MAX_PARALLEL, 8), thread_name_prefix="tool"
)


@dataclass
class PendingTool:
    """已提交、尚未取回结果的工具调用。"""

    future: Future
    name: str
    deadline: float          # time.monotonic() 口径
    timeout_s: float

    def result(self) -> ToolResult:
        """等到截止时间为止；超时、异常都转成 ToolResult，不向外抛。"""
        try:
            out = self.future.result(timeout=max(0.0, self.deadline - time.monotonic()))
        except FuturesTimeout:
            self.future.cancel()   # 尚未开始排队执行的可以直接取消
            return ToolResult.error(
                f"工具 '{self.name}' 执行超时（>{self.timeout_s}s），已放弃等待。"
                "请缩小输入范围或换一种方式",
                timeout_s=self.timeout_s,
            )
        except Exception as e:  # noqa: BLE001 —— 工具异常不扩散
            return ToolResult.error(f"工具 '{self.name}' 执行失败: {type(e).__name__}: {e}")
        if not isinstance(out, ToolResult):
            return ToolResult.error(f"工具 '{self.name}' 返回了非法类型 {type(out).__name__}")
        return ToolRegistry._truncate(self.name, out)


def _done(name: str, result: ToolResult) -> PendingTool:
    """校验 / 授权阶段就失败的调用：直接返回已完成的结果。"""
    fut: Future = Future()
    fut.set_result(result)
    return PendingTool(future=fut, name=name, deadline=float("inf"), timeout_s=0.0)


class ToolRegistry:
    def __init__(self, allow_write: bool = False) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self.allow_write = allow_write

    # ── 注册与描述 ──────────────────────────────────
    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"工具重复注册: {spec.name}")
        self._tools[spec.name] = spec

    @property
    def names(self) -> list[str]:
        return sorted(self._tools)

    def openai_tools(self) -> list[dict[str, Any]]:
        return [t.openai_schema() for t in self._tools.values()]

    def describe(self) -> str:
        lines = []
        for t in self._tools.values():
            mark = "" if t.risk is Risk.SAFE else f" [{t.risk.value}]"
            lines.append(f"- {t.name}{mark}: {t.description}")
        return "\n".join(lines)

    # ── 执行入口：先提交，再取结果 ──────────────────
    def submit(self, name: str, args: dict[str, Any] | None = None) -> PendingTool:
        """存在性 → 参数校验 → 风险授权 在当前线程同步完成；执行交给全局线程池。"""
        args = args or {}
        spec = self._tools.get(name)
        if spec is None:
            return _done(name, ToolResult.error(
                f"未知工具 '{name}'，可用工具: {self.names}"
            ))

        try:
            parsed = spec.args_model.model_validate(args)
        except ValidationError as e:
            detail = "; ".join(
                f"{'.'.join(str(x) for x in err['loc'])}: {err['msg']}"
                for err in e.errors()[:3]
            )
            return _done(name, ToolResult.error(
                f"工具 '{name}' 参数校验失败: {detail}。请按 schema 修正后重试",
                expected=spec.args_model.model_json_schema(),
            ))

        if spec.risk is Risk.WRITE and not self.allow_write:
            return _done(name, ToolResult.error(
                f"工具 '{name}' 有写副作用，需要人工授权。"
                "当前会话未开启 --allow-write，请改用只读方式或请用户确认",
                risk=spec.risk.value,
            ))
        if spec.risk is Risk.DANGEROUS:
            return _done(name, ToolResult.error(f"工具 '{name}' 属于危险操作，已禁用"))

        timeout = spec.timeout_s if spec.timeout_s is not None else config.TOOL_TIMEOUT_S
        return PendingTool(
            future=_POOL.submit(spec.fn, **parsed.model_dump()),
            name=name,
            deadline=time.monotonic() + timeout,
            timeout_s=timeout,
        )

    def call(self, name: str, args: dict[str, Any] | None = None) -> ToolResult:
        """同步入口：提交后立即等待。"""
        return self.submit(name, args).result()

    # ── 观测截断 ────────────────────────────────────
    @staticmethod
    def _truncate(name: str, res: ToolResult) -> ToolResult:
        """结构化工具自己控制长度，只有裸文本工具需要兜底截断。"""
        if res.meta.get("structured") or len(res.content) <= config.MAX_OBS_CHARS:
            return res
        original = len(res.content)
        res.content = res.content[: config.MAX_OBS_CHARS] + (
            f"\n...[观测已截断，原长 {original} 字符。"
            "如工具支持 offset 参数可续读]"
        )
        res.meta.update(truncated=True, original_chars=original)
        return res


def dumps(result: ToolResult) -> str:
    """给模型看的统一序列化：始终是合法 JSON。"""
    payload = {"ok": result.ok, "content": result.content}
    if result.meta:
        payload["meta"] = result.meta
    return json.dumps(payload, ensure_ascii=False)
