# Missing Values Agent

- **Class:** `MissingValuesAgent` (`src/fcagents/agents/missing_values_agent.py`)
- **Stage / Page:** `6. Missing values` (`missing`)
- **LangGraph Node ID:** `missing_values`
- **Execution Scope:** Per series (`per_series = True`)
- **Runs When:** After `OutliersAgent` when a fixed frequency is known and the series has numeric values.

## Definition & Purpose

Aligns each series onto its complete fixed-frequency timestamp grid, audits both missing timestamps and empty (`NaN`) cells (including points removed by `OutliersAgent`), recommends an imputation method based on data characteristics and seasonal history, and fills gaps so the prepared series (plus covariates and horizon rows) is ready for CSV export and forecasting.

## Main Functions

| Method | Behavior |
|---|---|
| `applies(state)` | Skips if no fixed frequency is known or the series has timestamps only. |
| `run_tools(state)` | Calls `missing_report()`, `pick_seasonal_period()`, `recommend_fill()`, and `fill_missing()`, updating `state.series` with the complete filled series. |
| `run(state, llm)` | Runs `BaseAgent.run()` and attaches `before` (pre-fill grid) and `filled_index` to `result.extras` so the UI highlights estimated values distinctly from real observations. |
| `decide(facts)` | Returns `complete` (`ok`), `left_missing` (`warning` when method is `none`), `long_gaps` (`warning` when a gap exceeds one season/24 steps or >30% of the grid was missing), or `filled` (`ok`). |
| `prompt_facts(facts)` | Sends grid size, missing breakdown, longest run, chosen/recommended method, and filled/remaining counts to the LangChain LCEL explanation prompt. |

## Tools Relied On

| Tool | Role |
|---|---|
| `tools.missing.missing_report` | Reindexes onto the full fixed-frequency grid, averages duplicates, drops off-grid timestamps, and counts missing timestamps, `NaN`s, and contiguous gap runs. |
| `tools.missing.recommend_fill` | Chooses `zero` (for count/sum aggregations), `seasonal` (when >= 2 full seasons exist), or `interpolate` otherwise. |
| `tools.missing.fill_missing` | Executes the selected imputation strategy (`interpolate`, `seasonal`, `ffill`, `bfill`, `zero`, or `none`). |
| `tools.missing.pick_seasonal_period` | Determines whether a seasonal period has enough history for seasonal imputation. |
| `tools.missing.full_grid` / `long_gap_threshold` | Builds the pre-fill grid snapshot and computes the long-gap warning threshold. |

## Decisions

| Decision | Status | Meaning |
|---|---|---|
| `complete` | `ok` | No timestamps or values are missing; series is ready as is. |
| `filled` | `ok` | Every missing value was imputed cleanly. |
| `long_gaps` | `warning` | Filled, but a long gap or >30% missing share makes estimates uncertain. |
| `left_missing` | `warning` | Values intentionally left missing (`none`); many models require complete grids. |

## User & Chat Controls

- **UI Controls:** Fill method dropdown (`auto`, `interpolate`, `seasonal`, `ffill`, `bfill`, `zero`, `none`), Download prepared series CSV button.
- **Chat Commands:** `"fill gaps by interpolation"`, `"use seasonal filling"`, `"forward fill the gaps"`, `"leave them missing"`, `"how many values were filled?"`.
