# Target Agent

- **Class:** `TargetAgent` (`src/fcagents/agents/target_agent.py`)
- **Stage / Page:** `2. Data` (`data`)
- **LangGraph Node ID:** `target`
- **Execution Scope:** Whole dataset (`per_series = False`)
- **Runs When:** After `TimeIndexAgent` finds a valid time column.

## Definition & Purpose

Selects what to forecast: one or more numeric target columns, and (for long-format data) one child series per series ID (up to `MAX_SERIES = 50`). Trailing rows after a series' last observed target value are separated as the **forecast horizon** rather than treated as missing data.

## Main Functions

| Method | Behavior |
|---|---|
| `applies(state)` | Skips if `state.time_col` is `None`. |
| `run_tools(state)` | Calls `target_candidates()`, `choose_targets()`, `choose_series()`, and `build_series()` for every `(target_col, series_id)` pair. Populates `state.children` (one child `PipelineState` per series) and `state.horizon_rows`. |
| `decide(facts)` | Returns `timestamps_only` (`warning`) if no numeric target exists, `capped` (`warning`) when more than 50 series are present, `multiple` (`ok`) for multi-series setups, or `single` (`ok`). |
| `prompt_facts(facts)` | Trims facts to chosen targets, `id_col`, series counts, horizon row count, unused numeric columns, and up to 8 series keys for the LangChain LCEL explanation prompt. |

## Tools Relied On

| Tool | Role |
|---|---|
| `tools.targets.target_candidates` | Lists candidate numeric columns excluding time, ID, and secondary date columns. |
| `tools.targets.choose_targets` | Selects target columns by user choice, column-name hints, or first numeric column. |
| `tools.targets.choose_series` | Selects series IDs in long-format datasets (all up to `MAX_SERIES`, longest first, or user-selected). |
| `tools.targets.build_series` | Builds a timestamp-indexed `pd.Series` for one `(target, series_id)` and separates trailing forecast-horizon rows. |
| `tools.time_index.detect_time_column` | Used to exclude secondary timestamp-like columns from target candidates. |

## Decisions

| Decision | Status | Meaning |
|---|---|---|
| `single` | `ok` | One series is forecast. |
| `multiple` | `ok` | Several series are forecast; every per-series agent runs on each child state. |
| `capped` | `warning` | More than 50 series found; the 50 longest are kept by default. |
| `timestamps_only` | `warning` | No numeric column to forecast; only timestamps are analyzed. |

## User & Chat Controls

- **UI Controls:** Target columns multiselect (`targets`), Series to forecast multiselect (`series_ids`).
- **Chat Commands:** `"use temp as the target"`, `"forecast sales and visits"`, `"forecast all series"`, `"switch to store_2"`.
