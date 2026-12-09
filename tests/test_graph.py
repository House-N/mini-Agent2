"""图与守卫测试：用脚本化 LLM 离线验证路由、重复阻断、预算终止、多轮会话、中断恢复。"""
from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import miniagent_pro.graph.nodes as nodes
from miniagent_pro import config
from miniagent_pro.graph import build_graph, find_orphans, make_checkpointer, repair_history
from miniagent_pro.graph.routing import (
    route_after_act,
    route_after_plan,
    route_after_reflect,
)
from miniagent_pro.llm import LLMNotConfigured
from miniagent_pro.state import initial_state, turn_input


class ScriptedLLM:
    """按脚本返回 AIMessage，模拟"先调工具、再给答案"或"死循环"。

    注意：每轮必须返回**新的**消息对象。LangGraph 的 add_messages 会按消息 id
    去重，复用同一个实例会导致历史不增长，图会提前收尾。
    """

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def bind_tools(self, _tools):
        return self

    def invoke(self, _messages):
        reply = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        return reply() if callable(reply) else reply


def _tool_call(call_id: str = "c1", name: str = "calculator", expression: str = "1+1"):
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": {"expression": expression},
                     "id": call_id, "type": "tool_call"}],
    )


def _run(monkeypatch, replies, limit=40):
    fake = ScriptedLLM(replies)
    monkeypatch.setattr(nodes, "_llm", lambda: fake)
    graph = build_graph()
    inputs = {**initial_state("测试任务", "tid"), "messages": [HumanMessage("测试任务")]}
    return graph.invoke(inputs, {"recursion_limit": limit}), fake


def test_route_plan_to_act():
    state = {"messages": [_tool_call()]}
    assert route_after_plan(state) == "act"


def test_route_plan_to_finalize():
    state = {"messages": [AIMessage(content="直接回答")]}
    assert route_after_plan(state) == "finalize"


def test_route_reflect_triggered():
    state = {"consecutive_errors": config.MAX_CONSECUTIVE_ERRORS}
    assert route_after_act(state) == "reflect"


def test_route_reflect_gives_up():
    state = {"errors": config.MAX_TOTAL_ERRORS}
    assert route_after_reflect(state) == "finalize"


def test_single_tool_then_answer(monkeypatch):
    result, fake = _run(monkeypatch, [_tool_call(), AIMessage(content="答案是 2")])
    assert result["finish_reason"] == "finish"
    assert result["steps"] == 2
    assert result["tool_calls"] == 1
    assert any(isinstance(m, ToolMessage) and m.status == "success" for m in result["messages"])
    assert "2" in result["messages"][-1].content


def test_repeat_call_blocked(monkeypatch):
    monkeypatch.setattr(config, "MAX_STEPS", 5)
    result, _ = _run(monkeypatch, [lambda: _tool_call("c1")])   # 每轮都是同一个调用
    contents = [m.content for m in result["messages"] if isinstance(m, ToolMessage)]
    assert any("重复调用" in c for c in contents), contents
    executed = [c for c in contents if "重复调用" not in c]
    assert len(executed) == config.MAX_REPEAT_CALLS


def test_step_budget_stops(monkeypatch):
    monkeypatch.setattr(config, "MAX_STEPS", 2)
    result, _ = _run(monkeypatch, [lambda: _tool_call("c1", expression="1+1")])
    assert result["finish_reason"] == "max_steps"
    assert result["steps"] == 2


def test_parallel_calls_keep_order(monkeypatch):
    parallel = AIMessage(content="", tool_calls=[
        {"name": "calculator", "args": {"expression": "1+1"}, "id": "a", "type": "tool_call"},
        {"name": "calculator", "args": {"expression": "2+2"}, "id": "b", "type": "tool_call"},
    ])
    result, _ = _run(monkeypatch, [parallel, AIMessage(content="4")])
    tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in tool_msgs] == ["a", "b"]
    assert "2" in tool_msgs[0].content and "4" in tool_msgs[1].content


# ── 多轮会话 ─────────────────────────────────────────────

def _run_turns(monkeypatch, tmp_path, name, replies_list):
    """在同一个 thread 上依次跑多轮，每轮换一个脚本化模型，返回各轮的最终状态。"""
    graph = build_graph(checkpointer=make_checkpointer(tmp_path / f"{name}.sqlite"))
    cfg = {"configurable": {"thread_id": name}, "recursion_limit": 60}
    results = []
    for i, replies in enumerate(replies_list):
        fake = ScriptedLLM(replies)
        monkeypatch.setattr(nodes, "_llm", lambda: fake)
        repair_history(graph, cfg)
        results.append(graph.invoke(turn_input(f"问题{i}", f"trace{i}", name), cfg))
    return graph, cfg, results


def test_second_turn_can_call_tools_and_resets_budget(monkeypatch, tmp_path):
    used = {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110}
    graph, cfg, (r1, r2) = _run_turns(monkeypatch, tmp_path, "t-reset", [
        [_tool_call("c1"), AIMessage(content="第一轮", usage_metadata=used)],
        # 第二轮先调工具（相同的参数、新的调用 id），再回答
        [_tool_call("c2"), AIMessage(content="第二轮", usage_metadata=used)],
    ])
    assert r1["finish_reason"] == "finish" and r1["steps"] == 2
    # 修复前：上一轮的 finish_reason 残留，第二轮的工具调用不会执行，直接输出"任务终止。"
    assert r2["finish_reason"] == "finish"
    assert r2["messages"][-1].content == "第二轮"
    assert isinstance(r2["messages"][-2], ToolMessage)          # 第二轮的工具确实执行了
    assert r2["steps"] == 2                                    # 步数按轮重置，而不是累计到 4
    assert r2["tool_calls"] == 1
    assert (r2["tokens_in"], r2["tokens_out"]) == (100, 10)    # 只有本轮回答那一步的用量，上一轮的已重置
    assert len(r2["repeat_counts"]) == 1                       # 重复计数同样不跨轮
    assert r2["trace_id"] == "trace1" and r2["thread_id"] == "t-reset"


def test_budget_exhausted_thread_is_usable_next_turn(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "MAX_TOKENS", 100)
    big = {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110}
    graph, cfg, (r1, r2) = _run_turns(monkeypatch, tmp_path, "t-budget", [
        [AIMessage(content="ok", usage_metadata=big)],
        [AIMessage(content="again")],
    ])
    assert r1["finish_reason"] == "finish"
    # 修复前：预算跨轮累计，第一轮用掉预算后这个会话每一轮都直接报 token_budget
    assert r2["finish_reason"] == "finish"
    assert r2["messages"][-1].content == "again"


def test_interrupted_run_is_repaired_before_next_turn(monkeypatch, tmp_path):
    graph, cfg, _ = _run_turns(monkeypatch, tmp_path, "t-crash", [
        [_tool_call("c1"), AIMessage(content="第一轮")],
    ])
    # 模拟进程被杀：模型已发出工具调用，act 还没执行
    graph.update_state(cfg, {
        "messages": [AIMessage(content="", tool_calls=[
            {"name": "calculator", "args": {"expression": "9+9"}, "id": "orphan", "type": "tool_call"},
        ])],
        "finish_reason": "",
    }, as_node="plan")
    assert graph.get_state(cfg).next == ("act",)
    assert find_orphans(graph.get_state(cfg).values["messages"]) == ["orphan"]

    assert repair_history(graph, cfg) == ["orphan"]

    fake = ScriptedLLM([AIMessage(content="继续")])
    monkeypatch.setattr(nodes, "_llm", lambda: fake)
    r2 = graph.invoke(turn_input("问题1", "trace1", "t-crash"), cfg)
    assert r2["finish_reason"] == "finish" and r2["messages"][-1].content == "继续"
    msgs = r2["messages"]
    # 修复前：悬空的 tool_call 后面直接接用户新消息，模型接口会拒绝整个请求
    assert find_orphans(msgs) == []
    orphan_at = [i for i, m in enumerate(msgs)
                 if getattr(m, "tool_calls", None) and m.tool_calls[0]["id"] == "orphan"][0]
    filled = msgs[orphan_at + 1]
    assert isinstance(filled, ToolMessage) and filled.tool_call_id == "orphan"
    assert filled.status == "error" and "中断" in filled.content


def test_repair_repairs_idle_history_in_place(monkeypatch, tmp_path):
    """历史中间就缺失响应、且会话当前空闲的情况，也要按位置补写而不是追加到末尾。"""
    graph, cfg, _ = _run_turns(monkeypatch, tmp_path, "t-idle", [
        [_tool_call("c1"), AIMessage(content="第一轮")],
    ])
    graph.update_state(cfg, {"messages": [AIMessage(content="", tool_calls=[
        {"name": "calculator", "args": {"expression": "1+2"}, "id": "old", "type": "tool_call"},
    ])]})
    assert repair_history(graph, cfg) == ["old"]
    msgs = graph.get_state(cfg).values["messages"]
    assert find_orphans(msgs) == [] and msgs[-1].tool_call_id == "old"


def test_repair_leaves_clean_history_alone(monkeypatch, tmp_path):
    graph, cfg, _ = _run_turns(monkeypatch, tmp_path, "t-clean", [
        [_tool_call("c1"), AIMessage(content="第一轮")],
    ])
    before = len(graph.get_state(cfg).values["messages"])
    assert repair_history(graph, cfg) == []
    assert len(graph.get_state(cfg).values["messages"]) == before


# ── 异常路径 ─────────────────────────────────────────────

class _ExplodingLLM:
    def __init__(self, exc):
        self.exc = exc

    def bind_tools(self, _tools):
        return self

    def invoke(self, _messages):
        raise self.exc


def test_llm_failure_terminates_gracefully(monkeypatch):
    monkeypatch.setattr(nodes, "_llm", lambda: _ExplodingLLM(RuntimeError("rate limited")))
    inputs = {**initial_state("测试任务", "tid"), "messages": [HumanMessage("测试任务")]}
    result = build_graph().invoke(inputs, {"recursion_limit": 40})
    # 修复前：异常直接冲出图，没有终止原因，也没有 trace
    assert result["finish_reason"] == "llm_error"
    assert "模型调用失败" in result["messages"][-1].content
    assert "rate limited" in result["last_error"]
    assert result["steps"] == 0


def test_missing_key_still_raises_config_error(monkeypatch):
    monkeypatch.setattr(nodes, "_llm", lambda: _ExplodingLLM(LLMNotConfigured("没有 key")))
    inputs = {**initial_state("测试任务", "tid"), "messages": [HumanMessage("测试任务")]}
    with pytest.raises(LLMNotConfigured):
        build_graph().invoke(inputs, {"recursion_limit": 40})


def test_excess_tool_calls_all_get_responses(monkeypatch):
    calls = [{"name": "calculator", "args": {"expression": f"{i}+1"}, "id": f"c{i}", "type": "tool_call"}
             for i in range(config.MAX_TOOL_CALLS + 2)]
    result, _ = _run(monkeypatch, [AIMessage(content="", tool_calls=calls), AIMessage(content="完成")])
    tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    # 修复前：超出上限的调用被静默丢弃，下一次请求会因为缺少响应被模型接口拒绝
    assert [m.tool_call_id for m in tool_msgs] == [c["id"] for c in calls]
    assert [m.status for m in tool_msgs] == ["success"] * config.MAX_TOOL_CALLS + ["error"] * 2
    assert "单轮最多调用" in tool_msgs[-1].content
    assert result["finish_reason"] == "finish" and result["errors"] == 2


def test_empty_answer_is_not_reported_as_success(monkeypatch):
    result, _ = _run(monkeypatch, [AIMessage(content="")])
    assert result["finish_reason"] == "empty_answer"
    assert "空回答" in result["messages"][-1].content
