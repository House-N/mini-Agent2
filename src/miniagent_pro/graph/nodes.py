"""四个图节点：plan / act / reflect / finalize。

每个节点只做一件事，失败处理、预算判断、工具执行都不互相耦合：
- plan      调模型，决定"调用工具"还是"给答案"；模型调用失败也要收口成终止原因
- act       执行工具调用（并行），把结果写回消息；每个 tool_call 都必须有回应
- reflect   连续失败时注入纠正提示，逼模型换路径
- finalize  收尾，写清终止原因，绝不把错误观测当答案
"""
from __future__ import annotations

import json
from functools import lru_cache

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from .. import config, guard
from ..llm import LLMNotConfigured, build_llm
from ..observability import brief, log_event, timer
from ..state import AgentState
from ..tools import ToolRegistry, ToolResult, dumps

SYSTEM_PROMPT = f"""你是一个可以使用工具的助手。工作规则：
1. 涉及事实、文档内容、计算时，先调用工具，不要凭记忆编造。
2. 一轮最多调用 {config.MAX_TOOL_CALLS} 个工具；互不依赖的可以放在同一轮并行调用。
3. 工具返回 ok=false 时，读 content 里的原因，修正参数或换工具；不要原样重复调用。
4. 返回内容里有 has_more=true 时，说明还没读完，用 next_offset 继续读；不要假装读全了。
5. 信息不足时明确说"根据现有资料无法确认"，并说明缺什么，不要编。
6. 最终回答简洁，给出依据（doc_id、计算结果或文件路径）。"""


@lru_cache(maxsize=1)
def _llm():
    """模型客户端只建一次，每一步复用；测试里整体替换成脚本化模型。"""
    return build_llm()


def _log(state: dict, event: str, **fields: object) -> None:
    """每条 trace 都带上 trace_id / thread_id，才能按轮、按会话两个粒度聚合。"""
    log_event(event, trace_id=state.get("trace_id"), thread_id=state.get("thread_id"), **fields)


def _usage(msg) -> tuple[int, int]:
    """兼容 OpenAI 标准 usage_metadata 与 DeepSeek 的 response_metadata。"""
    meta = getattr(msg, "usage_metadata", None) or {}
    if meta:
        return int(meta.get("input_tokens", 0)), int(meta.get("output_tokens", 0))
    raw = (getattr(msg, "response_metadata", None) or {}).get("token_usage", {})
    return int(raw.get("prompt_tokens", 0)), int(raw.get("completion_tokens", 0))


def plan_node(state: AgentState, registry: ToolRegistry) -> dict:
    reason = guard.budget_exceeded(state)
    if reason:
        _log(state, "budget_stop", reason=reason, steps=state.get("steps"),
             tokens=state.get("tokens_in", 0) + state.get("tokens_out", 0))
        return {"finish_reason": reason}

    messages = [SystemMessage(SYSTEM_PROMPT), *state.get("messages", [])]
    try:
        bound = _llm().bind_tools(registry.openai_tools())
        with timer() as t:
            resp = bound.invoke(messages)
    except LLMNotConfigured:
        raise  # 配置缺失不是运行时故障，交给 CLI 给出修复提示
    except Exception as e:  # noqa: BLE001 —— 网络 / 限流 / 响应异常都收口为终止原因
        detail = f"{type(e).__name__}: {e}"[:300]
        _log(state, "llm_error", error=detail, steps=state.get("steps"),
             tokens=state.get("tokens_in", 0) + state.get("tokens_out", 0))
        return {"finish_reason": "llm_error", "last_error": detail}

    tin, tout = _usage(resp)
    steps = state.get("steps", 0) + 1
    _log(state, "plan", step=steps, tool_calls=len(getattr(resp, "tool_calls", []) or []),
         tokens_in=tin, tokens_out=tout, ms=t["ms"])
    return {
        "messages": [resp],
        "steps": steps,
        "tokens_in": state.get("tokens_in", 0) + tin,
        "tokens_out": state.get("tokens_out", 0) + tout,
    }


def act_node(state: AgentState, registry: ToolRegistry) -> dict:
    last = state["messages"][-1]
    all_calls = list(getattr(last, "tool_calls", []) or [])
    overflow = all_calls[config.MAX_TOOL_CALLS:]
    counts = dict(state.get("repeat_counts", {}))

    errors = state.get("errors", 0)
    last_error = state.get("last_error", "")
    tool_messages: list[ToolMessage] = []
    round_failed = False
    if overflow:
        _log(state, "tool_calls_overflow", count=len(overflow),
             tools=[c["name"] for c in overflow])

    # 三类结果先算好，最后统一按模型给出的调用顺序回写
    results: dict[str, ToolResult] = {}
    runnable: list[dict] = []
    for i, call in enumerate(all_calls):
        if i >= config.MAX_TOOL_CALLS:
            # 超出单轮上限的调用：不执行，但必须回写一条错误结果。
            # 协议要求每个 tool_call 都有对应 tool_call_id 的响应，静默丢弃会让
            # 下一次模型请求直接被拒绝。
            results[call["id"]] = ToolResult.error(
                f"单轮最多调用 {config.MAX_TOOL_CALLS} 个工具，本次调用未执行。"
                "请拆到下一轮，只保留当前最必要的调用"
            )
            continue
        key = guard.call_key(call["name"], call.get("args", {}))
        counts[key] = counts.get(key, 0) + 1
        if guard.should_block(key, counts):
            results[call["id"]] = ToolResult.error(
                f"重复调用 {call['name']}（相同参数第 {counts[key]} 次），已阻止。"
                "请换参数、换工具，或直接说明无法完成",
                duplicate=True,
            )
            _log(state, "repeat_blocked", tool=call["name"])
        else:
            runnable.append(call)

    if runnable:
        # 先全部提交再逐个取结果：执行在全局线程池里并行，这里不需要再套一层线程池
        pending = [(c, registry.submit(c["name"], c.get("args", {}))) for c in runnable]
        for c, p in pending:
            results[c["id"]] = p.result()

    for call in all_calls:                    # 严格按调用顺序回写
        res = results[call["id"]]
        if not res.ok:
            round_failed = True
            errors += 1
            last_error = res.content
        tool_messages.append(_tool_message(call, res))
        _log(state, "tool", name=call["name"], ok=res.ok,
             args=brief(call.get("args", {})), chars=len(res.content))

    consecutive = state.get("consecutive_errors", 0)
    update: dict = {
        "messages": tool_messages,
        "tool_calls": state.get("tool_calls", 0) + len(all_calls),
        "repeat_counts": counts,
        "errors": errors,
        "consecutive_errors": consecutive + 1 if round_failed else 0,
        "last_error": last_error,
    }
    if errors >= config.MAX_TOTAL_ERRORS:
        update["finish_reason"] = "error"
    return update


def _tool_message(call: dict, res: ToolResult) -> ToolMessage:
    return ToolMessage(
        content=dumps(res),
        tool_call_id=call["id"],
        name=call["name"],
        status="success" if res.ok else "error",
    )


def reflect_node(state: AgentState) -> dict:
    note = (
        f"[reflect] 最近连续 {state.get('consecutive_errors', 0)} 轮工具调用失败。"
        f"最后一次错误：{state.get('last_error', '')[:300]}。"
        "不要重复同样的调用：换工具、缩小参数范围，或直接说明无法完成并给出已知信息。"
    )
    _log(state, "reflect", note=note[:200])
    return {"messages": [HumanMessage(note)], "consecutive_errors": 0}


def _last_success_excerpt(messages: list) -> str:
    """终止时附带的"已获得的信息"：只取正文，不把整段 JSON 原样丢给用户。"""
    for msg in reversed(messages):
        if isinstance(msg, ToolMessage) and msg.status == "success":
            try:
                content = msg.content if isinstance(msg.content, str) else str(msg.content)
                return str(json.loads(content).get("content", ""))[:200]
            except (ValueError, AttributeError):
                return str(msg.content)[:200]
    return ""


def finalize_node(state: AgentState) -> dict:
    reason = state.get("finish_reason") or "finish"
    messages = state.get("messages", [])
    last = messages[-1] if messages else None

    answered = (reason == "finish" and isinstance(last, AIMessage)
                and isinstance(last.content, str) and last.content.strip()
                and not last.tool_calls)
    if answered:
        update: dict = {"finish_reason": "finish"}
    else:
        # finish 但没有可用回答，说明模型返回了空内容；同样不能假装成功
        if reason == "finish":
            reason = "empty_answer"
        fallback = {
            "max_steps": f"达到最大步数（{config.MAX_STEPS}）仍未完成，已终止以避免无界循环。",
            "token_budget": f"token 预算（{config.MAX_TOKENS}）已耗尽，任务终止。",
            "error": f"工具累计失败 {state.get('errors', 0)} 次，无法可靠完成。",
            "llm_error": f"模型调用失败，任务终止：{state.get('last_error', '')}",
            "empty_answer": "模型返回了空回答，没有生成可用内容。请重试或换个问法。",
        }.get(reason, "任务终止。")
        known = _last_success_excerpt(messages)
        if known:
            fallback += f"\n已获得的部分信息：{known}"
        answer = fallback
        update = {"messages": [AIMessage(answer)], "finish_reason": reason}

    _log(state, "finalize", reason=update["finish_reason"],
         steps=state.get("steps"), tool_calls=state.get("tool_calls"),
         errors=state.get("errors"),
         tokens=state.get("tokens_in", 0) + state.get("tokens_out", 0))
    return update
