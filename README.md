# FinQA Agent Benchmark: ReAct vs Plan-and-Execute vs Multi-Agent

Which agent design answers financial questions most reliably? This project builds several LangGraph agents with the same tools and compares them on **FinQA**: numerical questions over earnings-report tables and text, such as *"What is the net change in net revenue during 2015 for Entergy?"*. All models run locally through **Ollama** (`qwen3:8b`), so the comparison is about agent architecture, not API model strength.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/agents-LangGraph-orange)
![Ollama](https://img.shields.io/badge/LLM-Ollama%20qwen3%3A8b-white)
![Status](https://img.shields.io/badge/status-in%20progress-yellow)

## Agents

| Agent | How it works | Status |
|---|---|---|
| **ReAct** | Single loop: think, call a tool, observe, repeat until it has the answer | Done |
| **Plan-and-Execute** | A planner writes a step list first; an executor runs each step with tools and appends results to state | Done |
| **Multi-agent supervisor** | A supervisor passes control between a researcher, a calculator and a writer, each with its own role | In progress |

## Tools shared by every agent

- `table_lookup`: finds the table rows that match a query
- `text_search`: finds relevant sentences in the narrative text around the table
- `calculator`: evaluates arithmetic safely, so the model never does mental math

The system prompt makes the agents look numbers up before calculating and forbids guessing, which targets the main FinQA failure: hallucinated or misread figures.

## Data

FinQA (IBM Research): 6,251 training and 1,147 test questions, each with a table, surrounding text and a gold answer and reasoning program. Stored in `data/`.

## Evaluation plan

- Exact match and numerical accuracy (within tolerance) on the FinQA test set
- Tool calls, LLM calls and latency per question
- Per-query tracing in **Langfuse**
- Paired significance tests (Wilcoxon) between agent designs
- Failure-mode analysis: wrong row, wrong arithmetic, unit errors, early stopping

## Project layout

```
data/            FinQA train / dev / test
src/agents/      react_agent.py, plan_execute_agent.py, multi_agent_supervisor_agent.py
src/tools/       calculator.py, table_lookup.py, text_search.py
notebooks/       dataset exploration, Langfuse-traced runs
```

## Run

```bash
ollama pull qwen3:8b
pip install -r requirements.txt
```

```python
import pandas as pd
from src.agents.react_agent import run_react_agent
from src.agents.plan_execute_agent import run_plan_and_execute_agent

row = pd.read_json("data/test.json").iloc[0]
qa = row["qa"]
context = " ".join(row["pre_text"] + row["post_text"])
print(run_react_agent(qa["question"], row["table"], context))
print(run_plan_and_execute_agent(qa["question"], row["table"], context))
```

## Tech stack

`LangGraph` · `LangChain` · `Ollama` · `Qwen3-8B` · `Langfuse` · `pandas` · `SciPy`
