"""条件路由：图往哪走，只由这里决定。

把"判断"和"执行"分开的好处：节点里不写 if goto，路由可以单独测，
换策略（比如加一个人工审批节点）只改这几个函数。
"""
from __future__ import annotations

from langchain_core.messages import AIMessage

from .. import config
from ..state import AgentState


def route_after_plan(state: AgentState) -> str:
    if state.get("finish_reason"):
        return "finalize"
    messages = state.get("messages", [])
    last = messages[-1] if messages else None
    if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
        return "act"
    return "finalize"


def route_after_act(state: AgentState) -> str:
    if state.get("finish_reason"):
        return "finalize"
    if state.get("consecutive_errors", 0) >= config.MAX_CONSECUTIVE_ERRORS:
        return "reflect"
    return "plan"


def route_after_reflect(state: AgentState) -> str:
    if state.get("errors", 0) >= config.MAX_TOTAL_ERRORS:
        return "finalize"
    return "plan"
