from langsmith_demo.agent import ask_agent, build_agent
from langsmith_demo.tools import calculator, get_weather
from evaluate_agent import contains_expected, target


def test_calculator_rejects_code_execution() -> None:
    try:
        calculator.invoke({"expression": "__import__('os').getcwd()"})
    except ValueError as exc:
        assert "basic arithmetic" in str(exc)
    else:
        raise AssertionError("Unsafe expression should fail")


def test_weather_is_deterministic() -> None:
    assert get_weather.invoke({"city": "上海"}) == "上海天气：多云，28°C（本地演示数据）"


def test_agent_calls_calculator(monkeypatch) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    build_agent.cache_clear()
    assert "84" in ask_agent("请计算 (18 + 24) * 2")


def test_agent_calls_weather(monkeypatch) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    build_agent.cache_clear()
    assert "上海天气：多云，28°C" in ask_agent("上海天气怎么样？")


def test_evaluation_target_and_scorer(monkeypatch) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    build_agent.cache_clear()
    outputs = target({"question": "请计算 7 * 8 + 1"})
    score = contains_expected(outputs, {"expected_contains": "57"})
    assert score["score"] == 1
