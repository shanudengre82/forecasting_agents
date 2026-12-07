# Time Index Agent

- **Class:** `TimeIndexAgent` (`src/fcagents/agents/time_index_agent.py`)
- **Stage / Page:** `2. Data` (`data`)
- **LangGraph Node ID:** `time_index`
- **Execution Scope:** Whole dataset (`per_series = False`)
- **Runs When:** Always (first agent in the `Data` stage).

## Definition & Purpose

Identifies which column holds the timestamps (supporting ISO dates, day-first dates, Unix epoch seconds/milliseconds, `YYYYMMDD`, and mixed formats) and, for long-format tables, detects the column that identifies individual time series.

## Main Functions

| Method | Behavior |
|---|---|
| `run_tools(state)` | Calls `detect_time_column(state.raw)`. Applies any user override (`state.time_col`), parses timestamps via `parse_time_column()`, and populates `state.time_col`, `state.time_method`, `state.id_col`, and `state.parsed_time`. |
| `decide(facts)` | Returns `not_found` (`error`, stops pipeline) if no column parses as timestamps, `ambiguous` (`warning`) if multiple plausible timestamp columns exist, or `found` (`ok`). |
| `prompt_facts(facts)` | Trims facts to row count, column list, chosen `time_col`, `id_col`, `n_series`, `ambiguous`, and top 3 timestamp candidates for the LangChain LCEL explanation prompt. |

## Tools Relied On

| Tool | Role |
|---|---|
| `tools.time_index.detect_time_column` | Scores every column as a timestamp candidate, detects long-format series-id columns, and identifies numeric target candidates. |
| `tools.time_index.parse_time_column` | Parses the selected column into a `pandas.Series` of `datetime64` values using the detected parse method. |

## Decisions

| Decision | Status | Meaning |
|---|---|---|
| `found` | `ok` | One clear time column identified; pipeline continues. |
| `ambiguous` | `warning` | Several plausible time columns exist; best one is used pending user confirmation. |
| `not_found` | `error` | No column parses as dates; pipeline stops (`_route()`). |

## User & Chat Controls

- **UI Controls:** Time column dropdown (`time_col`).
- **Chat Commands:** `"use <col> as the time column"`.
