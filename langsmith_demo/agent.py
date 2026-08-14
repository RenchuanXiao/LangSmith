from __future__ import annotations

import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import AIMessage
from langsmith import traceable

from langsmith_demo.local_model import LocalToolCallingModel
from langsmith_demo.tools import TOOLS


SYSTEM_PROMPT = """你是一个简洁、可靠的中文实验助手。
需要计算、查询天气或城市时间时必须调用对应工具，不要猜测工具结果。
天气工具返回的是固定的本地演示数据，请如实说明。"""


def load_environment() -> None:
    load_dotenv()
    if os.getenv("LANGSMITH_API_KEY"):
        os.environ.setdefault("LANGSMITH_TRACING", "true")
    else:
        os.environ["LANGSMITH_TRACING"] = "false"
    os.environ.setdefault("LANGSMITH_PROJECT", "local-tool-agent")


@lru_cache(maxsize=1)
def build_agent():
    load_environment()
    model_name = os.getenv("AGENT_MODEL", "local")
    if model_name == "local":
        model = LocalToolCallingModel()
    else:
        from langchain_openai import ChatOpenAI

        provider, separator, model_id = model_name.partition(":")
        if provider != "openai" or not separator or not model_id:
            raise ValueError("AGENT_MODEL must be 'local' or 'openai:<model-name>'")
        model = ChatOpenAI(model=model_id, temperature=0)

    return create_agent(
        model=model,
        tools=TOOLS,
        system_prompt=SYSTEM_PROMPT,
        name="local_tool_agent",
    )


@traceable(name="agent_request", run_type="chain")
def ask_agent(question: str) -> str:
    """Run one agent request; the full model/tool loop is nested in this trace."""
    result = build_agent().invoke(
        {"messages": [{"role": "user", "content": question}]},
        config={
            "run_name": "local_tool_agent",
            "tags": ["local-demo", "tool-agent"],
            "metadata": {"agent_model": os.getenv("AGENT_MODEL", "local")},
        },
    )
    final_message = result["messages"][-1]
    if not isinstance(final_message, AIMessage):
        raise RuntimeError("Agent did not return an AI message")
    return str(final_message.content)
