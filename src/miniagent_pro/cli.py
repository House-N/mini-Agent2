"""命令行入口：单次任务 / 多轮会话 / 观察每一步。

用法：
    python -m miniagent_pro.cli "RAG 的两阶段重排怎么做"
    python -m miniagent_pro.cli "读一下 workspace/notes.md" --thread dev --show-steps
    python -m miniagent_pro.cli "把结论写进 workspace/out.md" --allow-write
"""
from __future__ import annotations

import argparse
import sys

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from . import config
from .graph import build_graph, make_checkpointer, repair_history
from .llm import LLMNotConfigured
from .observability import new_trace_id
from .state import turn_input


def _describe(msg) -> str | None:
    if isinstance(msg, AIMessage):
        if getattr(msg, "tool_calls", None):
            names = ", ".join(c["name"] for c in msg.tool_calls)
            return f"  [plan] 调用工具: {names}"
        if msg.content:
            return None
    if isinstance(msg, ToolMessage):
        flag = "ok" if msg.status == "success" else "ERR"
        body = msg.content.replace("\n", " ")[:160]
        return f"  [tool:{msg.name}] {flag} {body}"
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="miniagent-pro", description="LangGraph Agent 工程框架")
    parser.add_argument("goal", nargs="?", help="任务描述；省略则进入交互输入")
    parser.add_argument("--thread", default="default", help="会话 ID，同 ID 会继承历史")
    parser.add_argument("--allow-write", action="store_true", help="允许有副作用的写入工具")
    parser.add_argument("--show-steps", action="store_true", help="打印每一步的计划与工具结果")
    parser.add_argument("--no-checkpoint", action="store_true", help="不落盘，纯内存运行")
    args = parser.parse_args(argv)

    goal = (args.goal or input("任务> ")).strip()
    if not goal:
        print("任务不能为空", file=sys.stderr)
        return 2

    try:
        saver = None if args.no_checkpoint else make_checkpointer()
        graph = build_graph(checkpointer=saver, allow_write=args.allow_write)
    except LLMNotConfigured as e:
        print(f"配置错误：{e}", file=sys.stderr)
        return 2

    trace_id = new_trace_id()
    cfg = {"configurable": {"thread_id": args.thread}, "recursion_limit": 80}

    has_history = False
    if saver:
        has_history = bool(graph.get_state(cfg).values.get("messages"))
        # 上次运行若停在工具调用之后，先补上缺失的工具结果，否则本轮请求会被模型接口拒绝
        repaired = repair_history(graph, cfg)
        if repaired:
            print(f"[thread={args.thread}] 上次运行中断，已为 {len(repaired)} 个未完成的工具调用补写结果")
        if has_history:
            print(f"[thread={args.thread}] 继承历史，继续对话")

    # 有无历史都用 turn_input：历史由 messages 通道累加，预算与 finish_reason 每轮重置
    inputs = turn_input(goal, trace_id, thread_id=args.thread)

    print(f"[trace={trace_id}] {goal}\n")
    final_state: dict = {}
    try:
        for snapshot in graph.stream(inputs, cfg, stream_mode="values"):
            final_state = snapshot
            if args.show_steps:
                line = _describe(snapshot["messages"][-1])
                if line:
                    print(line)
    except LLMNotConfigured as e:
        print(f"配置错误：{e}", file=sys.stderr)
        return 2

    messages = final_state.get("messages", [])
    answer = ""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and isinstance(msg.content, str) and msg.content:
            answer = msg.content
            break

    print("\n" + "=" * 60)
    print(answer or "(无回答)")
    print("=" * 60)
    print(
        f"finish={final_state.get('finish_reason', '?')} "
        f"steps={final_state.get('steps', 0)} "
        f"tools={final_state.get('tool_calls', 0)} "
        f"errors={final_state.get('errors', 0)} "
        f"tokens={final_state.get('tokens_in', 0)}+{final_state.get('tokens_out', 0)}"
    )
    return 0 if final_state.get("finish_reason") == "finish" else 1


if __name__ == "__main__":
    raise SystemExit(main())
