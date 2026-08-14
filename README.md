# Local Tool Agent with LangSmith

这是一个个人实验用的 LangChain Agent。默认模型完全在本地运行，不产生模型 API 费用；调用链、输入输出和离线评估结果可上传到免费的 LangSmith Cloud。

## 功能

- 安全的基础计算工具
- 固定演示天气查询工具
- 城市当前时间查询工具
- LangSmith tracing：Agent、模型和工具调用会显示为嵌套调用链
- LangSmith evaluation：自动创建数据集、运行实验并上传评分
- 可选 OpenAI 模型模式

## 1. 配置

在 [LangSmith](https://smith.langchain.com/) 免费注册并创建 API Key，然后执行：

```bash
cp .env.example .env
```

编辑 `.env`：

```dotenv
LANGSMITH_API_KEY=你的_LangSmith_API_Key
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=local-tool-agent
AGENT_MODEL=local
```

`.env` 已加入 `.gitignore`，不会提交密钥。

## 2. 安装

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

## 3. 运行 Agent

```bash
.venv/bin/python run_agent.py "请计算 (18 + 24) * 2"
.venv/bin/python run_agent.py "上海天气怎么样？"
.venv/bin/python run_agent.py "伦敦现在几点？"
```

打开 LangSmith 的 **Observability → Traces**，选择 `local-tool-agent` 项目，即可看到输入、输出、模型决策和工具调用。

## 4. 运行评估

```bash
.venv/bin/python evaluate_agent.py
```

脚本会：

1. 创建 `local-tool-agent-evaluation` 数据集（已经存在时复用）。
2. 对三个示例运行 Agent。
3. 使用确定性的 `contains_expected` evaluator 评分。
4. 将 experiment、traces 和 scores 上传到 LangSmith。

打开 LangSmith 的 **Datasets & Experiments** 查看结果。

## 可选：使用 OpenAI 模型

在 `.env` 中改为：

```dotenv
AGENT_MODEL=openai:gpt-5-mini
OPENAI_API_KEY=你的_OpenAI_API_Key
```

其余运行命令不变。
