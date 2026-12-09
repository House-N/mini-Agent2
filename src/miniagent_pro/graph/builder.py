"""图装配：把四个节点和三条条件边连起来。

    START → plan ──有 tool_calls──→ act ──正常──→ plan
              │                      │
              │                  连续失败
              │                      ↓
              └──无 tool_calls──→ finalize ←── reflect
"""
from __future__ import annotations

import sqlite3
from functools import partial
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from .. import config
from ..state import AgentState
from ..tools import ToolRegistry, build_registry
from .nodes import act_node, finalize_node, plan_node, reflect_node
from .routing import route_after_act, route_after_plan, route_after_reflect


def make_checkpointer(path: Path | None = None) -> SqliteSaver:
    """SQLite 持久化：进程重启后同一 thread_id 能接着跑。"""
    db = Path(path or config.CHECKPOINT_DB)
    db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db), check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    return SqliteSaver(conn)


def build_graph(
    checkpointer: SqliteSaver | None = None,
    allow_write: bool = False,
    registry: ToolRegistry | None = None,
):
    reg = registry or build_registry(allow_write=allow_write)
    graph = StateGraph(AgentState)

    graph.add_node("plan", partial(plan_node, registry=reg))
    graph.add_node("act", partial(act_node, registry=reg))
    graph.add_node("reflect", reflect_node)
    graph.add_node("finalize", finalize_node)

    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", route_after_plan,
                                {"act": "act", "finalize": "finalize"})
    graph.add_conditional_edges("act", route_after_act,
                                {"plan": "plan", "reflect": "reflect", "finalize": "finalize"})
    graph.add_conditional_edges("reflect", route_after_reflect,
                                {"plan": "plan", "finalize": "finalize"})
    graph.add_edge("finalize", END)

    return graph.compile(checkpointer=checkpointer)
