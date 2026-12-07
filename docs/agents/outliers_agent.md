# Outliers Agent

- **Class:** `OutliersAgent` (`src/fcagents/agents/outliers_agent.py`)
- **Stage / Page:** `5. Outliers` (`outliers`)
- **LangGraph Node ID:** `outliers`
- **Execution Scope:** Per series (`per_series = True`)
- **Runs When:** After `HolidaysAgent` when a fixed frequency is known and at least `MIN_POINTS` observed values exist.

## Definition & Purpose

Compares each non-protected observation against a trend + seasonal baseline and flags values whose robust residual z-score exceeds the user's sensitivity threshold. Holiday-affected timestamps from `HolidaysAgent` (`state.protected_index`) are never flagged. Follows a strict human-in-the-loop contract: **nothing is mutated until the user chooses** per point (or in bulk) to `keep`, `remove` (creating a gap for `MissingValuesAgent`), or `replace`.

## Main Functions

| Method | Behavior |
|---|---|
| `applies(state)` | Skips if no fixed frequency is known or fewer than `MIN_POINTS` values exist. |
| `run_tools(state)` | Picks seasonal period via `pick_seasonal_period()`, runs `detect_outliers()`, applies user actions via `apply_outlier_actions()`, updates `state.series`, and annotates the flagged-points table with current actions and replacements. |
| `run(state, llm)` | Runs `BaseAgent.run()` and attaches `table`, `expected` baseline series, and `protected` index to `result.extras` for the interactive editor and chart. |
| `decide(facts)` | Returns `none_found` (`ok`), `flagged` (`warning` while any flagged point remains `"undecided"`), or `handled` (`ok` once every flagged point has a user decision). |
| `prompt_facts(facts)` | Sends threshold, checked/flagged/protected counts, largest z-score, action counts, and top 5 flagged points to the LangChain LCEL explanation prompt. |

## Tools Relied On

| Tool | Role |
|---|---|
| `tools.outliers.detect_outliers` | Computes trend + seasonal expected values, robust z-scores, suggestions (`replace` when `|z| >= 5`, else `keep`), and skips `protected_index` dates. |
| `tools.outliers.apply_outlier_actions` | Applies user `keep` / `remove` / `replace` decisions to produce the cleaned series without altering undecided points. |
| `tools.missing.pick_seasonal_period` | Selects the largest candidate seasonal period supported by the series length. |

## Decisions

| Decision | Status | Meaning |
|---|---|---|
| `none_found` | `ok` | No observation deviates significantly from the expected pattern. |
| `flagged` | `warning` | Candidate outliers found with undecided points (kept unchanged until decided). |
| `handled` | `ok` | Every flagged point has an explicit user decision applied. |

## User & Chat Controls

- **UI Controls:** Sensitivity dropdown (`3.0`, `3.5`, `5.0`), editable per-point action/replacement table, bulk buttons (`Apply suggestions`, `Keep all`, `Clear choices`).
- **Chat Commands:** `"apply the suggestions"`, `"remove all outliers"`, `"keep them all"`, `"be more sensitive"`.
