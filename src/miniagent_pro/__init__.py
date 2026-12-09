"""mini-Agent-Pro：基于 LangGraph 的 Agent 工程框架。

与 v1（手写 for 循环）的核心差异：
- 状态显式化 → 可持久化、中断后可恢复（checkpointer + thread_id + repair_history）
- 节点职责单一 → plan / act / reflect / finalize，路由由条件边决定
- 工具契约化 → Pydantic 校验 + 超时 + 截断 + 续读 + 权限分级
- 预算守卫 → 步数 / token / 重复调用 / 连续错误四道闸，按轮重置
- 可观测 → 每节点耗时、token 用量、工具调用落 JSONL trace
"""

__version__ = "0.1.0"
