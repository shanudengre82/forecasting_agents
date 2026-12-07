# Forecasting Agents Reference

Every agent in `fcagents` follows the same architectural contract defined in `src/fcagents/core/agent.py` (`BaseAgent`) and executes as a node inside a compiled **LangGraph `StateGraph`** (`src/fcagents/core/graph.py`):

> **Design principle:** Deterministic tools (`pandas`/`numpy`) compute every fact → rule-based logic makes every decision → a small LLM explains the result through a **LangChain LCEL chain** (`ChatPromptTemplate | FcAgentsChatModel | StrOutputParser`). No routing decision ever depends on LLM output.

## Shared Agent Lifecycle (`BaseAgent`)

| Method | Responsibility |
|---|---|
| `applies(state)` | Optional guard returning a skip reason (or `None` to run). |
| `run_tools(state)` | Calls deterministic functions in `fcagents.tools.*`, updates `PipelineState`, and returns JSON-serializable `facts`. |
| `decide(facts)` | Pure rule-based verdict returning `Decision(status, decision, confidence, summary, next_step)`. |
| `prompt_facts(facts)` | Trims `facts` into a compact dictionary suitable for small local LLMs. |
| `run(state, llm)` | Orchestrates `run_tools` → `decide` → PII redaction → `invoke_prompt(...)` (LangChain LCEL through `GuardedLLMBackend`) → records an `AgentResult` on `state.findings[self.name]` inside a tracing span. |

Agents with `per_series = True` are executed across every series in `state.children` by `run_per_series()` (`src/fcagents/core/multi.py`), which folds per-series verdicts into a single combined `AgentResult` and makes at most one LLM explanation call per stage.

## Pipeline Overview

```mermaid
flowchart LR
  data["Imported data (CSV/TSV/JSON/Excel/Parquet)"] --> exploration["1. Data Exploration Agent"]
  exploration -->|clean / findings| time_index["2. Time Index Agent"]
  exploration -->|empty| stop["Stop & ask user"]
  time_index -->|found / ambiguous| target["3. Target Agent"]
  time_index -->|not_found| stop
  target -->|single / multiple series| covariates["4. Covariates Agent"]
  covariates -->|each series| regularity["5. Regularity Agent"]
  regularity -->|irregular / user freq| resampling["6. Resampling Agent"]
  regularity -->|regular / with gaps| frequency["7. Frequency Agent"]
  regularity -->|insufficient_data| stop
  resampling -->|resampled / sparse| frequency
  resampling -->|too_few_points| stop
  frequency --> holidays["8. Holidays Agent"]
  holidays -->|holiday days protected| outliers["9. Outliers Agent"]
  outliers -->|removed points become gaps| missing_values["10. Missing Values Agent"]
```

## Agent Index

| # | Agent | Stage / Page | LangGraph Node | Scope | Documentation |
|---|---|---|---|---|---|
| 1 | `DataExplorationAgent` | `1. Explore` (`explore`) | `exploration` | Whole dataset | [exploration_agent.md](exploration_agent.md) |
| 2 | `TimeIndexAgent` | `2. Data` (`data`) | `time_index` | Whole dataset | [time_index_agent.md](time_index_agent.md) |
| 3 | `TargetAgent` | `2. Data` (`data`) | `target` | Whole dataset | [target_agent.md](target_agent.md) |
| 4 | `CovariatesAgent` | `2. Data` (`data`) | `covariates` | Whole dataset | [covariates_agent.md](covariates_agent.md) |
| 5 | `RegularityAgent` | `2. Data` (`data`) | `regularity` | Per series | [regularity_agent.md](regularity_agent.md) |
| 6 | `ResamplingAgent` | `3. Resampling` (`resampling`) | `resampling` | Per series | [resampling_agent.md](resampling_agent.md) |
| 7 | `FrequencyAgent` | `3. Resampling` (`resampling`) | `frequency` | Per series | [frequency_agent.md](frequency_agent.md) |
| 8 | `HolidaysAgent` | `4. Holidays` (`holidays`) | `holidays` | Per series | [holidays_agent.md](holidays_agent.md) |
| 9 | `OutliersAgent` | `5. Outliers` (`outliers`) | `outliers` | Per series | [outliers_agent.md](outliers_agent.md) |
| 10 | `MissingValuesAgent` | `6. Missing values` (`missing`) | `missing_values` | Per series | [missing_values_agent.md](missing_values_agent.md) |

See also: [LangChain, LangGraph, Chat Sessions & Memory Architecture](../workflow_langchain_langgraph.md).
