from __future__ import annotations

import os

from langsmith import Client, evaluate

from langsmith_demo.agent import ask_agent, load_environment


DATASET_NAME = "local-tool-agent-evaluation"
EXAMPLES = [
    {
        "inputs": {"question": "请计算 (18 + 24) * 2"},
        "outputs": {"expected_contains": "84"},
    },
    {
        "inputs": {"question": "上海天气怎么样？"},
        "outputs": {"expected_contains": "上海天气：多云，28°C"},
    },
    {
        "inputs": {"question": "请计算 7 * 8 + 1"},
        "outputs": {"expected_contains": "57"},
    },
]


def ensure_dataset(client: Client) -> None:
    if client.has_dataset(dataset_name=DATASET_NAME):
        return
    dataset = client.create_dataset(
        dataset_name=DATASET_NAME,
        description="Deterministic arithmetic and weather checks for the local tool agent.",
    )
    client.create_examples(dataset_id=dataset.id, examples=EXAMPLES)
    print(f"已创建 LangSmith 数据集：{DATASET_NAME}")


def target(inputs: dict) -> dict:
    return {"answer": ask_agent(inputs["question"])}


def contains_expected(outputs: dict, reference_outputs: dict) -> dict:
    expected = str(reference_outputs["expected_contains"])
    answer = str(outputs["answer"])
    return {
        "key": "contains_expected",
        "score": int(expected in answer),
        "comment": f"Expected answer to contain: {expected!r}",
    }


def main() -> None:
    load_environment()
    if not os.getenv("LANGSMITH_API_KEY"):
        raise SystemExit("请在项目的 .env 文件中填写 LANGSMITH_API_KEY。")

    client = Client()
    ensure_dataset(client)
    evaluate(
        target,
        data=DATASET_NAME,
        evaluators=[contains_expected],
        experiment_prefix="local-tool-agent",
        description="Local deterministic tool-agent evaluation",
        max_concurrency=1,
        client=client,
    )
    print("评估已上传。请打开 https://smith.langchain.com/ 查看 Datasets & Experiments。")


if __name__ == "__main__":
    main()
