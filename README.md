# mini-Agent-Pro

一个用 **LangChain / LangGraph** 搭建的 Agent 工程骨架：把「模型决策 → 工具调用 → 结果写回 → 受控终止」这条循环，显式编排成一张可持久化、可测试、可观测的状态图。

技术栈：Python 3.10+ · LangGraph · LangChain-OpenAI · Pydantic v2 · SQLite Checkpointer · DeepSeek（OpenAI 兼容接口）

> **项目定位**：面向单机、单用户场景的学习与二次开发骨架。目标是让每一步决策、每一次工具调用和每一次终止都有据可查，而不是提供一个开箱即用的在线服务。

## 它能做什么

- **图编排**：`plan → act → reflect → finalize` 四个节点 + 三条条件边，路由逻辑独立可测。
- **状态持久化**：SQLite Checkpointer 按 `thread_id` 保存消息、步数与错误状态，支持多轮会话与中断后继续对话。
- **工具协议与沙箱**：Pydantic 模型同时生成工具 Schema 与服务端参数校验；`SAFE / WRITE / DANGEROUS` 三级权限，文件读写限制在 `workspace/` 内。
- **长输出可续读**：读取类工具返回 `total_chars / has_more / next_offset`，模型可分段取回完整内容，不会把截断结果当作全文。
- **收敛守卫**：步数、token 预算、重复调用、连续错误四道独立闸，任何异常路径都有明确终止原因。
- **结构化可观测**：每轮输出 JSONL trace，记录节点耗时、token、工具成功失败与终止原因。

仓库自带 24 篇语料与 **33 项离线测试**（无需 API key），覆盖路径越界、写权限、续读拼接、并行按序回写、循环终止与中断恢复。

## 快速开始

要求 Python 3.10+，以及一个 DeepSeek（或任意 OpenAI 兼容）API key。

```bash
git clone https://github.com/House-N/mini-Agent2.git
cd mini-Agent2

cp .env.example .env      # 填入 DEEPSEEK_API_KEY
pip install -e .

miniagent-pro "RAG 的两阶段重排怎么做？先检索再回答" --show-steps
pytest -q                 # 33 项离线测试，不调用模型
```

`miniagent-pro` 是安装后注册的命令行入口，等价于 `python -m miniagent_pro.cli`。

| 参数 | 作用 |
|---|---|
| `--thread <id>` | 指定会话 ID，同一 ID 自动继承历史 |
| `--show-steps` | 打印每一步的工具调用与观测结果 |
| `--allow-write` | 显式放行有副作用的写入工具（默认禁用） |
| `--no-checkpoint` | 纯内存运行，不落盘 |

## 一次真实运行

```bash
miniagent-pro "RAG 的两阶段重排怎么做？先检索再回答" --show-steps
```

`--show-steps` 会展示中间步骤，末尾汇总本轮状态（内容以 `...` 省略）：

```
[trace=b3b28efddac8] RAG 的两阶段重排怎么做？先检索再回答

  [plan] 调用工具: search_docs
  [tool:search_docs] ok {"hits": [{"doc_id": "...", "score": 0.82, "snippet": "..."}], ...}
  [plan] 调用工具: read_doc
  [tool:read_doc] ok {"doc_id": "...", "total_chars": 1240, "has_more": false, ...}

============================================================
（模型基于检索到的原文生成回答，并标注所引用的 doc_id）
============================================================
finish=finish steps=3 tools=3 errors=0 tokens=7037+660
```

同一个 `--thread` 下继续追问，会直接继承上一轮历史：

```bash
miniagent-pro "我上一个问题问的是什么？" --thread demo
```

输出会提示 `[thread=demo] 继承历史，继续对话`。

## 架构

```
START → plan ──有 tool_calls──→ act ──正常──→ plan
          │                      │
          │                 连续失败 ≥ 2
          │                      ↓
          │                   reflect ──→ plan
          │                      │
          └──无 tool_calls──→ finalize ←── 超总错误数 / 超预算
                                  ↓
                                 END
```

| 节点 | 职责 |
|---|---|
| `plan` | 调用模型，产出工具调用或最终答案；入口先检查预算 |
| `act` | 并行执行工具（单轮最多 4 个），按调用顺序回写 `ToolMessage` |
| `reflect` | 连续失败时注入纠正提示，引导模型更换策略 |
| `finalize` | 写明终止原因；错误观测不会进入最终回答 |

## 目录结构

```
src/miniagent_pro/
  config.py          模型、预算、路径（集中配置，全部来自环境变量）
  state.py           AgentState：消息 + 预算 + 守卫计数
  llm.py             OpenAI 兼容客户端 + 重试
  guard.py           四道闸的判定逻辑
  observability.py   JSONL trace + 计时
  tools/
    base.py          ToolResult / ToolSpec / Risk
    registry.py      唯一入口：校验 → 授权 → 超时 → 截断
    builtin.py       计算器（AST 白名单）、时间、单位换算
    files.py         沙箱列目录 / 分片读 / 受控写
    rag.py           BM25 检索 + read_doc 续读
  graph/
    nodes.py         plan / act / reflect / finalize
    routing.py       三条条件边（可单独测试）
    builder.py       装配 + SQLite checkpointer
    recover.py       中断恢复：为未完成的工具调用补写结果
  cli.py             命令行入口
tests/               33 项离线测试
```

## 实现要点

**自建 StateGraph**：预算、守卫与路由条件都写在项目内，行为可直接定位到 `graph/routing.py`，无需依赖框架预置 agent 的内部实现。

**两段式检索**：`search_docs` 只返回 120 字摘要与 `doc_id`，需要原文再调 `read_doc`。先定位再取内容，避免把整个语料库塞进上下文。

**续读写进工具契约**：`read_file` / `read_doc` 返回 `total_chars`、`has_more`、`next_offset`，模型据此判断是否读完、从何处继续；分段结果可精确拼回原文。

**守卫留在图节点**：工具层不持有历史，无法判断「这一步是否与上一步重复」；`repeat_counts` 由 `act` 节点维护，因此重复调用守卫放在图内。token 预算独立于步数，两者分别记账。

**预算按轮重置**：`steps / tokens / errors / repeat_counts` 每轮通过 `turn_input()` 归零，只有 `messages` 跨轮累积——预算约束的是单次任务开销，而不是整个会话。

**每个工具调用都有回应**：超出单轮上限的调用会回写错误结果；进程中断后，下一轮开始前由 `repair_history()` 为未完成的调用补写「未执行」，保证发给模型的消息序列始终合法。

**参数与路径都视为不可信输入**：`doc_id` 只接受语料目录内的文件名，`read_file` 拒绝 `../`；工具参数经 Pydantic 校验后才执行。

**检索选型**：语料规模为 24 篇，BM25 已足够且无需额外依赖，因此没有引入向量数据库。

## 可观测

每次运行写 `runs/traces.jsonl`，一行一事件：

```json
{"event":"plan","trace_id":"b3b28efddac8","thread_id":"demo","step":3,"tool_calls":0,"tokens_in":3595,"tokens_out":26,"ms":872.48}
{"event":"tool","trace_id":"b3b28efddac8","thread_id":"demo","name":"search_docs","ok":true,"args":{"query":"两阶段重排"},"chars":612}
{"event":"finalize","trace_id":"b3b28efddac8","thread_id":"demo","reason":"finish","steps":3,"tool_calls":3,"errors":0,"tokens":7697}
```

`trace_id` 对应一轮任务，`thread_id` 对应一个会话，可按任一粒度聚合。工具参数只记录前 120 个字符，避免一次大文件写入把日志撑大。`repeat_blocked`、`tool_calls_overflow`、`llm_error`、`budget_stop`、`reflect` 等事件可直接用于定位问题。

## 终止原因

| `finish_reason` | 含义 |
|---|---|
| `finish` | 模型给出了最终回答 |
| `max_steps` | 达到决策轮数上限 |
| `token_budget` | 本轮 token 预算耗尽 |
| `error` | 工具累计失败次数达到上限 |
| `llm_error` | 模型调用失败（网络、限流、响应异常），重试后仍失败 |
| `empty_answer` | 模型返回了空内容 |

除 `finish` 外都会明确告知原因，并附带已获得的部分信息；错误或半截内容不会被当作回答返回。

## 后续计划

- **逐次人工审批**：用 `interrupt()` + `Command(resume=...)` 替代当前全局写开关
- **服务化**：FastAPI + SSE 流式输出
- **行为评测**：任务成功率、工具选择准确率、p95 与 token 成本的数据集及回归脚本
- **长对话**：历史摘要压缩与跨会话记忆
- **执行隔离**：工具超时取消，并将工具返回内容按不可信数据处理
- **分布式**：多进程场景下替换为 Postgres checkpointer

欢迎通过 Issue 反馈问题或建议。
