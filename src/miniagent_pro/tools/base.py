"""工具契约：参数模型、统一返回、风险分级。

为什么每个工具都要有 args_model：
1) 同一份 Pydantic 模型既生成给模型看的 JSON Schema，又做服务端校验，
   避免"模型编参数、工具直接崩"；
2) 校验失败的报错能带期望格式，模型下一轮能自己修；
3) 风险分级让"只读"和"有副作用"的工具走不同通道。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Type

from pydantic import BaseModel


class Risk(str, Enum):
    SAFE = "safe"            # 纯计算 / 只读，可直接执行
    WRITE = "write"          # 有副作用，需显式授权
    DANGEROUS = "dangerous"  # 命令执行类，默认不注册


class ToolResult(BaseModel):
    ok: bool
    content: str
    meta: dict[str, Any] = {}

    @classmethod
    def error(cls, message: str, **meta: Any) -> "ToolResult":
        return cls(ok=False, content=f"ERROR: {message}", meta=meta)


@dataclass
class ToolSpec:
    name: str
    description: str
    args_model: Type[BaseModel]
    fn: Callable[..., ToolResult]
    risk: Risk = Risk.SAFE
    timeout_s: float | None = None
    tags: tuple[str, ...] = field(default_factory=tuple)

    def openai_schema(self) -> dict[str, Any]:
        """转成 OpenAI function calling 的 schema。"""
        params = self.args_model.model_json_schema()
        params.pop("title", None)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": params,
            },
        }
