from __future__ import annotations

import re
from typing import Any, Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool


_CITIES = ("北京", "上海", "深圳", "广州", "杭州", "成都", "伦敦", "纽约", "东京")


class LocalToolCallingModel(BaseChatModel):
    """A deterministic local model for a zero-cost tool-calling demo.

    It is deliberately small: it recognizes arithmetic, weather, and local-time
    requests, emits standard tool calls, and summarizes tool results. LangChain
    still executes the normal agent/model/tool loop, so LangSmith captures the
    same trace structure as it would for a hosted chat model.
    """

    model_name: str = "local-deterministic-tool-model"

    @property
    def _llm_type(self) -> str:
        return self.model_name

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model_name": self.model_name}

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> LocalToolCallingModel:
        del tools, tool_choice, kwargs
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del stop, run_manager, kwargs
        tool_results = self._trailing_tool_results(messages)
        if tool_results:
            answer = "；".join(str(message.content) for message in tool_results)
            return self._result(AIMessage(content=answer))

        question = self._last_question(messages)
        tool_call = self._select_tool(question)
        if tool_call is None:
            answer = "我可以帮你进行基础计算，并查询演示天气或城市当前时间。"
            return self._result(AIMessage(content=answer))
        return self._result(AIMessage(content="", tool_calls=[tool_call]))

    @staticmethod
    def _result(message: AIMessage) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=message)])

    @staticmethod
    def _last_question(messages: list[BaseMessage]) -> str:
        for message in reversed(messages):
            if isinstance(message, HumanMessage):
                return str(message.content)
        return ""

    @staticmethod
    def _trailing_tool_results(messages: list[BaseMessage]) -> list[ToolMessage]:
        results: list[ToolMessage] = []
        for message in reversed(messages):
            if isinstance(message, ToolMessage):
                results.append(message)
            elif results:
                break
        return list(reversed(results))

    def _select_tool(self, question: str) -> dict[str, Any] | None:
        city = next((name for name in _CITIES if name in question), "北京")
        if "天气" in question or "weather" in question.lower():
            return self._tool_call("get_weather", {"city": city})
        if any(keyword in question for keyword in ("几点", "时间")) or "time" in question.lower():
            return self._tool_call("get_local_time", {"city": city})

        expression = self._extract_expression(question)
        if expression:
            return self._tool_call("calculator", {"expression": expression})
        return None

    @staticmethod
    def _extract_expression(question: str) -> str | None:
        normalized = (
            question.replace("×", "*")
            .replace("÷", "/")
            .replace("（", "(")
            .replace("）", ")")
        )
        candidates = re.findall(r"[\d\s+\-*/%.()]+", normalized)
        candidates = [candidate.strip() for candidate in candidates]
        candidates = [candidate for candidate in candidates if any(ch.isdigit() for ch in candidate)]
        if not candidates:
            return None
        return max(candidates, key=len)

    @staticmethod
    def _tool_call(name: str, args: dict[str, Any]) -> dict[str, Any]:
        return {
            "name": name,
            "args": args,
            "id": f"call_{name}",
            "type": "tool_call",
        }
