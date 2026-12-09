"""全局配置：模型、预算、工具约束、沙箱路径。

设计要点：
- 所有阈值集中一处，调参不改业务代码；
- 密钥只从环境变量 / .env 读取，不进代码、不进日志；
- 沙箱根目录与源码目录分离，工具无法越界读写。
"""
from __future__ import annotations

import os
from pathlib import Path

# config.py -> miniagent_pro -> src -> 项目根
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_env() -> None:
    """极简 .env 加载：已存在的环境变量优先，不覆盖外部注入的配置。"""
    candidates = (
        PROJECT_ROOT / ".env",
        PROJECT_ROOT.parent / "RAG" / ".env",   # 本地开发时复用 RAG 项目的 key
    )
    for candidate in candidates:
        if not candidate.exists():
            continue
        for line in candidate.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_env()

# ── 模型 ──────────────────────────────────────────────
API_KEY = os.environ.get("DEEPSEEK_API_KEY", "").strip()
BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip()
MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat").strip()

# ── 循环预算（四道闸）─────────────────────────────────
MAX_STEPS = int(os.environ.get("MAX_STEPS", "12"))                  # 决策轮数上限
MAX_TOOL_CALLS = int(os.environ.get("MAX_TOOL_CALLS", "4"))         # 单轮并行调用上限
MAX_PARALLEL = int(os.environ.get("MAX_PARALLEL", "4"))             # 单轮并行上限；线程池按它留一倍余量
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "60000"))             # 累计 token 预算
MAX_REPEAT_CALLS = int(os.environ.get("MAX_REPEAT_CALLS", "2"))     # 同参重复上限
MAX_CONSECUTIVE_ERRORS = int(os.environ.get("MAX_CONSECUTIVE_ERRORS", "2"))  # 触发 reflect
MAX_TOTAL_ERRORS = int(os.environ.get("MAX_TOTAL_ERRORS", "5"))     # 终止阈值

# ── 工具约束 ──────────────────────────────────────────
TOOL_TIMEOUT_S = float(os.environ.get("TOOL_TIMEOUT_S", "15"))
MAX_OBS_CHARS = int(os.environ.get("MAX_OBS_CHARS", "6000"))
READ_DEFAULT_LIMIT = int(os.environ.get("READ_DEFAULT_LIMIT", "4000"))

# ── 路径 ──────────────────────────────────────────────
WORKSPACE_DIR = Path(os.environ.get("WORKSPACE_DIR") or (PROJECT_ROOT / "workspace")).resolve()
CORPUS_DIR = Path(os.environ.get("CORPUS_DIR") or (PROJECT_ROOT / "data" / "corpus")).resolve()
RUNS_DIR = PROJECT_ROOT / "runs"
CHECKPOINT_DB = RUNS_DIR / "checkpoints.sqlite"
TRACE_FILE = RUNS_DIR / "traces.jsonl"

for _d in (WORKSPACE_DIR, RUNS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ── 检索 ──────────────────────────────────────────────
RETRIEVE_TOPK = int(os.environ.get("RETRIEVE_TOPK", "4"))
