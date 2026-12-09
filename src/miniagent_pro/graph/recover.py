"""中断恢复：让一个"跑到一半断了"的会话能继续对话。

断点来自进程被杀、断网、超时退出等，此时 checkpoint 里可能停在任意位置：

1. 模型已经发出了工具调用，但 act 节点没来得及执行 —— 历史末尾是一条没有
   响应的 AIMessage(tool_calls)。
2. 工具执行完了，下一轮 plan 还没跑 —— 历史本身是完整的。

第 1 种如果直接续聊，发给模型的消息序列会是 "工具调用 → 用户新消息"，中间缺了
工具结果。OpenAI 协议要求每个 tool_call 都必须有同 id 的响应，否则请求直接被拒，
而且这个会话之后每一轮都会失败。

做法：新开一轮之前扫描历史，给每个没有响应的 tool_call 补一条状态为 error 的
ToolMessage（"上次运行中断，该调用未执行"）。补上的结果会留在历史里，模型看到
后知道这次调用没有结果，可以重新发起。

注意：这是"修复历史后开新一轮"，不是"接着跑完上次那个任务"。要续跑未完成的
任务，需要另外实现重放未完成的节点，并处理写操作重复执行的幂等问题。
"""
from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, RemoveMessage, ToolMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES

from ..tools import ToolResult, dumps


def find_orphans(messages: list) -> list[str]:
    """返回所有没有 ToolMessage 响应的 tool_call id。"""
    answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    return [
        call["id"]
        for msg in messages
        if isinstance(msg, AIMessage)
        for call in (getattr(msg, "tool_calls", None) or [])
        if call["id"] not in answered
    ]


def repair_history(graph, config: dict[str, Any]) -> list[str]:
    """检查某个会话的历史并修复断点，返回被补写的 tool_call id。

    只在发现中断时才写 checkpoint；正常会话不受影响。
    """
    snapshot = graph.get_state(config)
    messages = list(snapshot.values.get("messages", []))
    orphans = set(find_orphans(messages))
    if not orphans:
        return []

    repaired: list = []
    for msg in messages:
        repaired.append(msg)
        if isinstance(msg, AIMessage):
            for call in getattr(msg, "tool_calls", None) or []:
                if call["id"] in orphans:
                    repaired.append(ToolMessage(
                        content=dumps(ToolResult.error(
                            "上次运行在此中断，该调用未执行、没有结果。如仍需要，请重新调用"
                        )),
                        tool_call_id=call["id"],
                        name=call["name"],
                        status="error",
                    ))

    # 会话停在 act 之前时 LangGraph 不知道这条更新算哪个节点写的，需要显式指定；
    # 停在别处或已空闲时不需要。补写后遗留的待执行节点，会在新一轮输入到来时被丢弃。
    pending = bool(snapshot.next)
    graph.update_state(
        config,
        {"messages": [RemoveMessage(REMOVE_ALL_MESSAGES), *repaired]},
        as_node="act" if pending else None,
    )
    return sorted(orphans)
