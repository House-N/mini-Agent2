# mini-Agent-Pro

基于 **LangGraph** 的 Agent 工程骨架：图编排、状态持久化、工具沙箱、预算守卫、结构化可观测。

> 定位说明：这是一个**可运行、可测试、可讲解**的工程骨架，不是生产系统。
> 它解决的是"Agent 如何可控地跑起来"，不包含多租户、鉴权、分布式部署。

## 与 v1（手写 for 循环）的差异

| 维度 | v1 | Pro |
|---|---|---|
| 编排 | `for` 循环 + 局部变量 | `StateGraph` 四节点 + 条件边 |
| 状态 | 进程内，退出即丢 | `TypedDict` + SQLite checkpointer，按 `thread_id` 隔离 |
| 多轮会话 | 不支持 | 同一 thread 自动继承历史；预算按轮重置，中断的会话自动修复后可继续 |
| 工具协议 | 字符串参数 + 手写校验 | Pydantic 模型 → 同时生成 JSON Schema 与服务端校验 |
| 权限 | 无 | `SAFE / WRITE / DANGEROUS` 分级，写操作需 `--allow-write` |
| 沙箱 | 无 | 文件工具限制在 `workspace/` 内，`../` 直接拒绝 |
| 长输出 | 截断后无路可走 | 返回 `total_chars / has_more / next_offset`，支持续读拼接 |
| 守卫 | 步数 + 重复调用 | 四道闸：步数 / token 预算 / 重复调用 / 连续错误 |
| 可观测 | 文本日志 | 分节点 JSONL：耗时、token、工具名、成功失败、终止原因 |
| 测试 | 42 项（算法+契约） | 33 项（工具安全边界 + 图路由 + 守卫 + 续读 + 多轮会话 + 中断恢复 + 异常路径） |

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

- **plan**：调模型，产出工具调用或最终答案；入口先查预算
- **act**：并行执行工具（最多 4 个），按调用顺序回写 `ToolMessage`
- **reflect**：连续失败时注入纠正提示，逼模型换路径而不是原地重试
- **finalize**：写清终止原因；错误观测永远不会被当成最终答案

## 目录

```
src/miniagent_pro/
  config.py          模型、预算、路径（集中配置）
  state.py           AgentState：消息 + 预算 + 守卫计数
  llm.py             DeepSeek（OpenAI 兼容）+ 重试
  guard.py           四道闸的判定逻辑
  observability.py   JSONL trace + 计时
  tools/
    base.py          ToolResult / ToolSpec / Risk
    registry.py      唯一入口：校验→授权→超时→截断
    builtin.py       计算器（AST 白名单）、时间、单位换算
    files.py         沙箱列目录 / 分片读 / 受控写
    rag.py           BM25 检索 + read_doc 续读
  graph/
    nodes.py         plan / act / reflect / finalize
    routing.py       三条条件边（可单独测试）
    builder.py       装配 + SQLite checkpointer
    recover.py       中断恢复：给没有响应的工具调用补写结果
  cli.py             命令行入口
tests/               33 项离线测试（不需要 API key）
```

## 快速开始

仓库地址：<https://github.com/House-N/mini-Agent2>

```bash
# 0) 克隆
git clone https://github.com/House-N/mini-Agent2.git
cd mini-Agent2

# 1) 配置密钥：复制模板并填入 DEEPSEEK_API_KEY
cp .env.example .env

# 2) 安装（editable）
pip install -e .

# 3) 跑一个需要检索的任务
python -m miniagent_pro.cli "RAG 的两阶段重排怎么做？先检索再回答" --show-steps

# 4) 多轮会话：同一个 thread 会继承历史
python -m miniagent_pro.cli "我上一个问题问的是什么？" --thread demo

# 5) 写入工具默认禁用，显式授权才可用
python -m miniagent_pro.cli "把结论写到 workspace/out.md" --allow-write

# 6) 离线测试（不调模型）
pytest -q
```

## 关键设计决策

**为什么不用 `create_react_agent`**
预置 agent 把预算、守卫、路由藏在内部，出问题只能读框架源码。这里自己建图：每一步在哪、为什么停、停在哪，都能在 `routing.py` 里一眼看到。

**为什么检索只返回摘要**
`search_docs` 每条只给 120 字片段 + `doc_id`，要原文必须 `read_doc`。这是两段式设计：先定位再取内容，避免一次把整库塞进上下文。它也天然构成"信息不完整 → 下一步补齐"的闭环。

**为什么续读要放进工具契约**
只截断不给出路，模型只能猜。`read_file` / `read_doc` 返回 `total_chars`、`has_more`、`next_offset`，模型看到就知道"还没读完、从哪继续"，而不是把半截内容当全文。

**为什么重复守卫放在 act，不放在 ToolRegistry**
工具层拿不到历史，不知道"这一步和上一步是否相同"。只有图节点能看到 `repeat_counts`，所以守卫必须在 `act`。

**为什么 token 预算要独立于步数**
一次 `read_doc` 可能吃掉几千 token，三步就可能超预算；反过来，十二步全是计算器也花不了多少。两个维度必须分开记。

**为什么预算按轮重置，而不是按会话累计**
预算的目的是约束"一次任务最多烧多少"，不是给整个会话设上限。所有计数里只有 `messages` 跨轮累积，`steps / tokens / errors / repeat_counts` 每轮通过 `turn_input()` 归零。否则会有两个后果：上一轮的 `finish_reason` 会让下一轮在调完工具后被直接路由到 finalize；预算用完过的会话之后每一轮都无法再调用模型。

**为什么每个工具调用都必须有回应**
模型一轮可能发出超过上限的调用，进程也可能在工具执行前被杀。两种情况下如果只是丢弃调用，发给模型的历史里就会出现"没有结果的工具调用"，下一次请求会被模型接口直接拒绝。所以超出上限的调用会回写一条错误结果；中断的会话在下一轮开始前由 `repair_history()` 补写"未执行"的结果。

**为什么不接向量库**
语料只有 24 篇，BM25 足够且零依赖。引 Milvus / pgvector 属于为架构而架构，面试也讲不出必要性。

**为什么 doc_id 也要校验**
工具参数都是模型生成的，等同不可信输入。`read_doc` 的 `doc_id` 如果直接拼路径，`../../README` 就能读到语料目录之外。所以它只接受语料目录内的文件名，不包含任何路径字符。

## 可观测

每次运行写 `runs/traces.jsonl`，一行一事件：

```json
{"event":"plan","trace_id":"b3b28efddac8","thread_id":"demo","step":3,"tool_calls":0,"tokens_in":3595,"tokens_out":26,"ms":872.48}
{"event":"tool","trace_id":"b3b28efddac8","thread_id":"demo","name":"search_docs","ok":true,"args":{"query":"两阶段重排"},"chars":612}
{"event":"finalize","trace_id":"b3b28efddac8","thread_id":"demo","reason":"finish","steps":3,"tool_calls":3,"errors":0,"tokens":7697}
```

`trace_id` 对应一轮任务，`thread_id` 对应一个会话，可以按任一粒度聚合。工具参数只记录前 120 个字符，避免一次大文件写入把日志撑到几十万字。
可直接 `grep` / `jq` 聚合；`repeat_blocked`、`tool_calls_overflow`、`llm_error`、`budget_stop`、`reflect` 这些事件就是线上排障的抓手。

## 异常与终止原因

| finish_reason | 含义 |
|---|---|
| `finish` | 模型给出了最终回答 |
| `max_steps` | 达到决策轮数上限 |
| `token_budget` | 本轮 token 预算耗尽 |
| `error` | 工具累计失败次数达到上限 |
| `llm_error` | 模型调用失败（网络、限流、响应异常），已重试仍失败 |
| `empty_answer` | 模型返回了空内容 |

除 `finish` 外都会明确告知原因，并附带已获得的部分信息，不会把错误或半截内容当成回答。

## 已知边界（下一阶段）

- **人工审批**：目前写操作靠 `--allow-write` 全局开关，下一步用 `interrupt()` 做逐次审批
- **续跑未完成的任务**：`repair_history()` 只保证中断后的会话能继续对话，不会接着跑完上次中断的那一步
- **上下文长度**：完整历史每步都会重新发送，还没有摘要压缩，长对话会超出上下文窗口
- **工具超时**：超时只结束等待，正在运行的工具线程无法被终止；卡死的工具多了会占满线程池
- **提示注入**：工具读回的内容没有按"不可信数据"处理
- **服务化**：还没有 FastAPI / SSE 流式输出
- **评测**：还缺数据集与回归脚本（成功率、工具选择准确率、p95、token）
- **长期记忆**：多轮靠 checkpoint，还没有摘要压缩与跨会话记忆
- **并发**：SQLite 单机可用，多进程需要换 Postgres checkpointer

## 面试怎么讲

1. **为什么用图而不是循环？** 状态显式化才能持久化；节点职责单一才能单独测；路由独立才能加审批节点而不动执行逻辑。
2. **工具返回不完整怎么办？** 工具契约里带 `total_chars / has_more / next_offset`，模型据此续读；续读失败则 reflect 换路径，拿不到就明确说不知道。
3. **怎么防死循环？** 四道闸分工：步数管总成本、重复调用管原地打转、连续错误触发反思、总错误数兜底终止；终止时如实报告，不编答案。
4. **会话中断了怎么办？** 新一轮开始前扫描历史，给没有响应的工具调用补写"未执行"的结果，保证发给模型的消息序列始终合法；预算按轮重置，所以用完预算的会话下一轮仍可使用。
