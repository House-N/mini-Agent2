"""预算与循环守卫：把"什么时候该停"从业务逻辑里抽出来。

四个阈值管四件不同的事，混在一起就会互相顶：
- MAX_STEPS          最多决策几轮（控制整体成本）
- MAX_REPEAT_CALLS   同一个调用最多重复几次（防原地打转）
- MAX_CONSECUTIVE_ERRORS  连续错几次触发反思（防越错越乱）
- MAX_TOTAL_ERRORS   总共错几次直接终止（防长尾拖死）
"""
from __future__ import annotations

import json
from typing import Any

from . import config


def call_key(name: str, args: dict[str, Any]) -> str:
    """同一工具 + 同一参数 = 同一个指纹，与参数顺序无关。"""
    return f"{name}|{json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)}"


def budget_exceeded(state: dict[str, Any]) -> str | None:
    """返回终止原因；None 表示还能继续。"""
    if state.get("steps", 0) >= config.MAX_STEPS:
        return "max_steps"
    if state.get("tokens_in", 0) + state.get("tokens_out", 0) >= config.MAX_TOKENS:
        return "token_budget"
    if state.get("errors", 0) >= config.MAX_TOTAL_ERRORS:
        return "error"
    return None


def should_block(key: str, counts: dict[str, int]) -> bool:
    """同参调用次数超过 MAX_REPEAT_CALLS 后拦截（计数在 act 节点每轮累加）。"""
    return counts.get(key, 0) > config.MAX_REPEAT_CALLS
