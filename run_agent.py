from __future__ import annotations

import argparse
import os

from langchain_core.tracers.langchain import wait_for_all_tracers

from langsmith_demo.agent import ask_agent, load_environment


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local tool agent with LangSmith tracing")
    parser.add_argument(
        "question",
        nargs="?",
        default="请计算 (18 + 24) * 2",
        help="Question for the agent",
    )
    args = parser.parse_args()

    load_environment()
    if not os.getenv("LANGSMITH_API_KEY"):
        print("提示：未设置 LANGSMITH_API_KEY，本次调用只在本地运行，不会上传 trace。")

    answer = ask_agent(args.question)
    wait_for_all_tracers()
    print(f"问题：{args.question}")
    print(f"回答：{answer}")
    print(f"LangSmith 项目：{os.getenv('LANGSMITH_PROJECT', 'local-tool-agent')}")


if __name__ == "__main__":
    main()
