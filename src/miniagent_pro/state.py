"""图状态定义。

为什么要显式 state：v1 把步数、错误计数、历史全塞在 for 循环的局部变量里，
进程一退出就没了。这里把它们摊到 TypedDict 上，checkpointer 才能按
thread_id 存盘，做到多会话隔离与中断恢复。

两条约定（违反任何一条都会让多轮会话出错）：
1. 只有 messages 是跨轮累积的；steps / tokens / errors / repeat_counts 都是
   "单轮预算"，每个新回合必须重置，否则上一轮的 finish_reason 会让下一轮
   直接被路由到 finalize，预算耗尽过的会话也会永久不可用。
2. 每一轮都通过 turn_input() 构造输入，不要手写 {"messages": [...]}。
"""
from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    # 消息历史：add_messages 负责追加 / 按 id 覆盖，节点只返回增量
    messages: Annotated[list[AnyMessage], add_messages]

    goal: str                 # 本轮任务，防止长对话后被冲淡
    steps: int                # 本轮已用决策轮数
    tool_calls: int           # 本轮累计工具调用次数
    errors: int               # 本轮累计错误数
    consecutive_errors: int   # 连续错误轮数（触发 reflect）
    repeat_counts: dict[str, int]   # (工具+参数) 指纹 -> 次数
    tokens_in: int            # 本轮累计输入 token
    tokens_out: int           # 本轮累计输出 token
    finish_reason: str        # finish / max_steps / token_budget / error / llm_error
    last_error: str
    trace_id: str             # 本轮的 trace id，用于关联 runs/traces.jsonl
    thread_id: str            # 会话 id，trace 里按会话聚合用


def initial_state(goal: str, trace_id: str, thread_id: str = "") -> AgentState:
    """一轮任务的起始状态：所有预算计数归零。"""
    return AgentState(
        goal=goal,
        steps=0,
        tool_calls=0,
        errors=0,
        consecutive_errors=0,
        repeat_counts={},
        tokens_in=0,
        tokens_out=0,
        finish_reason="",
        last_error="",
        trace_id=trace_id,
        thread_id=thread_id,
    )


def turn_input(goal: str, trace_id: str, thread_id: str = "") -> dict:
    """新开一轮的图输入：用户消息 + 重置后的预算。

    有无历史都传同一份输入。messages 通道由 add_messages 追加，其余字段整体
    覆盖，所以旧会话的历史得以保留，而计数不会跨轮累计。
    """
    return {**initial_state(goal, trace_id, thread_id), "messages": [HumanMessage(goal)]}
