"""内置工具：计算器、时间、单位换算。全部只读或纯计算，可安全并发。"""
from __future__ import annotations

import ast
import math
import operator
from datetime import datetime

from pydantic import BaseModel, Field

from .base import ToolResult, ToolSpec

# ── 安全计算器 ────────────────────────────────────────
_BIN_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.FloorDiv: operator.floordiv,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {"sqrt": math.sqrt, "abs": abs, "min": min, "max": max,
          "log": math.log, "sin": math.sin, "cos": math.cos}


def _round(x: float, ndigits: float | None = None) -> float:
    """round 的位数必须是 int；AST 求值时所有字面量都被转成了 float，这里转回去。"""
    return round(x) if ndigits is None else round(x, int(ndigits))


_FUNCS["round"] = _round

MAX_EXPR_LEN = 200
MAX_NODES = 80
MAX_EXPONENT = 100
MAX_RESULT = 1e12


class NoArgs(BaseModel):
    """无参数工具占位模型（BaseModel 本身不能生成 schema）。"""


class CalcArgs(BaseModel):
    expression: str = Field(description="算术表达式，例如 (3+4)*2 或 sqrt(16)+log(10)")


def safe_calc(expression: str) -> float:
    """AST 白名单求值，不用 eval；同时限制长度、节点数、指数与结果量级。"""
    if not expression.strip():
        raise ValueError("表达式为空")
    if len(expression) > MAX_EXPR_LEN:
        raise ValueError(f"表达式过长（>{MAX_EXPR_LEN} 字符）")
    tree = ast.parse(expression, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > MAX_NODES:
        raise ValueError("表达式结构过于复杂")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float)) or isinstance(node.value, bool):
                raise ValueError("只允许数字常量")
            return float(node.value)
        if isinstance(node, ast.BinOp):
            op = _BIN_OPS.get(type(node.op))
            if op is None:
                raise ValueError(f"不允许的运算符 {type(node.op).__name__}")
            left, right = _eval(node.left), _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
                raise ValueError(f"指数过大（|{right}|>{MAX_EXPONENT}）")
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
                raise ValueError("除数不能为 0")
            if isinstance(node.op, ast.Pow) and left == 0 and right < 0:
                raise ValueError("0 不能取负指数")
            out = op(left, right)
            if isinstance(out, complex):
                raise ValueError("不支持复数结果（如对负数开偶次方根）")
            return out
        if isinstance(node, ast.UnaryOp):
            op = _UNARY.get(type(node.op))
            if op is None:
                raise ValueError("不允许的一元运算")
            return op(_eval(node.operand))
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCS:
                raise ValueError("不允许的函数调用")
            if node.keywords:
                raise ValueError("不允许关键字参数")
            return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
        raise ValueError(f"不允许的语法节点 {type(node).__name__}")

    result = _eval(tree)
    if not math.isfinite(result):
        raise ValueError("结果不是有限数")
    if abs(result) > MAX_RESULT:
        raise ValueError(f"结果超出量级上限 {MAX_RESULT:g}")
    return result


def _calculator(expression: str) -> ToolResult:
    value = safe_calc(expression)
    pretty = str(int(value)) if value == int(value) else f"{value:.10g}"
    return ToolResult(ok=True, content=f"{expression} = {pretty}", meta={"value": value})


def _now() -> ToolResult:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S (%A)")
    return ToolResult(ok=True, content=f"当前时间: {ts}", meta={"iso": datetime.now().isoformat()})


class UnitArgs(BaseModel):
    value: float = Field(description="待换算的数值")
    from_unit: str = Field(description="源单位：m/km/mile/ft/kg/g/lb/c/f/k")
    to_unit: str = Field(description="目标单位，同源单位族")


_LEN = {"m": 1.0, "km": 1000.0, "mile": 1609.344, "ft": 0.3048}
_WGT = {"kg": 1.0, "g": 0.001, "lb": 0.45359237}


def _unit_convert(value: float, from_unit: str, to_unit: str) -> ToolResult:
    src, dst = from_unit.lower(), to_unit.lower()
    if src == dst:
        return ToolResult(ok=True, content=f"{value} {src} = {value} {dst}")
    if src in _LEN and dst in _LEN:
        out = value * _LEN[src] / _LEN[dst]
    elif src in _WGT and dst in _WGT:
        out = value * _WGT[src] / _WGT[dst]
    elif {src, dst} <= {"c", "f", "k"}:
        celsius = {"c": value, "f": (value - 32) * 5 / 9, "k": value - 273.15}[src]
        out = {"c": celsius, "f": celsius * 9 / 5 + 32, "k": celsius + 273.15}[dst]
    else:
        raise ValueError(f"不支持的单位组合 {src} -> {dst}")
    return ToolResult(ok=True, content=f"{value} {src} = {out:.4f} {dst}", meta={"value": out})


def builtin_specs() -> list[ToolSpec]:
    return [
        ToolSpec(
            "calculator", "计算算术表达式，支持 +-*/、幂、sqrt/log/abs 等函数",
            CalcArgs, lambda expression: _calculator(expression),
        ),
        ToolSpec(
            "now", "获取当前日期与时间", NoArgs, lambda: _now(),
            tags=("time",),
        ),
        ToolSpec(
            "unit_convert", "单位换算：长度、重量、温度",
            UnitArgs, lambda value, from_unit, to_unit: _unit_convert(value, from_unit, to_unit),
        ),
    ]
