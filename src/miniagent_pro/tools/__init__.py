"""工具包入口：一处装配所有工具。"""
from __future__ import annotations

from .base import Risk, ToolResult, ToolSpec
from .builtin import builtin_specs
from .files import file_specs
from .rag import rag_specs
from .registry import ToolRegistry, dumps

__all__ = [
    "Risk", "ToolResult", "ToolSpec", "ToolRegistry", "dumps",
    "build_registry",
]


def build_registry(allow_write: bool = False) -> ToolRegistry:
    reg = ToolRegistry(allow_write=allow_write)
    for spec in (*builtin_specs(), *file_specs(), *rag_specs()):
        reg.register(spec)
    return reg
