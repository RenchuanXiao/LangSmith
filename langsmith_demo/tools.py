from __future__ import annotations

import ast
import operator
from datetime import datetime
from zoneinfo import ZoneInfo

from langchain.tools import tool


_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _evaluate_node(node: ast.AST) -> int | float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _evaluate_node(node.left)
        right = _evaluate_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 10:
            raise ValueError("Exponent is limited to 10")
        return _BINARY_OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _UNARY_OPERATORS[type(node.op)](_evaluate_node(node.operand))
    raise ValueError("Only basic arithmetic operators and parentheses are supported")


@tool
def calculator(expression: str) -> str:
    """Safely calculate a basic arithmetic expression."""
    if len(expression) > 100:
        raise ValueError("Expression is too long")
    parsed = ast.parse(expression, mode="eval")
    result = _evaluate_node(parsed.body)
    return f"{expression} = {result}"


_WEATHER = {
    "北京": "晴，26°C",
    "上海": "多云，28°C",
    "深圳": "阵雨，30°C",
    "广州": "多云，31°C",
    "杭州": "晴间多云，29°C",
    "成都": "小雨，24°C",
}


@tool
def get_weather(city: str) -> str:
    """Get deterministic demo weather for a supported Chinese city."""
    weather = _WEATHER.get(city)
    if weather is None:
        supported = "、".join(_WEATHER)
        return f"没有 {city} 的演示天气数据。支持的城市：{supported}。"
    return f"{city}天气：{weather}（本地演示数据）"


_TIMEZONES = {
    "北京": "Asia/Shanghai",
    "上海": "Asia/Shanghai",
    "深圳": "Asia/Shanghai",
    "广州": "Asia/Shanghai",
    "杭州": "Asia/Shanghai",
    "成都": "Asia/Shanghai",
    "伦敦": "Europe/London",
    "纽约": "America/New_York",
    "东京": "Asia/Tokyo",
}


@tool
def get_local_time(city: str) -> str:
    """Get the current local time for a supported city."""
    timezone = _TIMEZONES.get(city)
    if timezone is None:
        supported = "、".join(_TIMEZONES)
        return f"不支持城市 {city}。支持的城市：{supported}。"
    current = datetime.now(ZoneInfo(timezone))
    return f"{city}当前时间：{current:%Y-%m-%d %H:%M:%S %Z}"


TOOLS = [calculator, get_weather, get_local_time]
