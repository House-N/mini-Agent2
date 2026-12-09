"""LLM 客户端：DeepSeek（OpenAI 兼容协议）+ 内建重试。

用 ChatOpenAI 而不是自己拼 httpx：function calling、工具调用解析、
重试与超时都由框架兜住，我们只负责业务语义。
"""
from __future__ import annotations

from langchain_openai import ChatOpenAI

from . import config


class LLMNotConfigured(RuntimeError):
    """没有可用密钥时抛出，CLI 会给出可执行的修复提示。"""


def build_llm(temperature: float = 0.0, max_retries: int = 2) -> ChatOpenAI:
    if not config.API_KEY:
        raise LLMNotConfigured(
            "未配置 DEEPSEEK_API_KEY。二选一：\n"
            "  1) 复制 .env.example 为 .env 并填入 key\n"
            "  2) 确认 ../RAG/.env 里已有 DEEPSEEK_API_KEY"
        )
    return ChatOpenAI(
        model=config.MODEL,
        api_key=config.API_KEY,
        base_url=config.BASE_URL,
        temperature=temperature,
        max_retries=max_retries,
        timeout=60,
        # 本机 httpx2 的 Brotli 解码器与 openai SDK 不兼容，
        # 只协商 gzip/deflate 可绕过，不影响功能与体积。
        default_headers={"Accept-Encoding": "gzip, deflate"},
    )
