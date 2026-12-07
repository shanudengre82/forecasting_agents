# Data Exploration Agent

- **Class:** `DataExplorationAgent` (`src/fcagents/agents/exploration_agent.py`)
- **Stage / Page:** `1. Explore` (`explore`)
- **LangGraph Node ID:** `exploration`
- **Execution Scope:** Whole dataset (`per_series = False`)
- **Runs When:** Always (first step after importing a dataset).

## Definition & Purpose

Profiles the imported dataset (CSV, TSV, JSON/JSONL, Excel `.xlsx`/`.xls`, or Parquet) before forecasting begins. It audits column types, missingness, duplicate rows, constant columns, distribution skewness, IQR-based univariate anomalies, and pairwise feature correlations so users understand their data before selecting timestamps and targets.

## Main Functions

| Method | Behavior |
|---|---|
| `run_tools(state)` | Calls `explore_dataset(state.raw, corr_method=state.corr_method)`. Returns compact JSON facts and caches the full `profile_table` and `corr_matrix` DataFrames for UI rendering. |
| `decide(facts)` | Returns `empty` (`error`) for 0-row/0-col datasets, `findings` (`warning` if duplicates, high missingness, or constant columns exist; `ok` if mild skew, IQR outliers, or strong correlations exist), or `clean` (`ok`). |
| `prompt_facts(facts)` | Trims facts to shape, column kinds, missing %, duplicate count, top skewed/IQR columns, and top 5 correlated pairs for the LangChain LCEL explanation prompt. |
| `run(state, llm)` | Runs `BaseAgent.run()` and attaches `profile_table` and `corr_matrix` to `result.extras` (kept out of LLM prompts). |

## Tools Relied On

| Tool | Role |
|---|---|
| `tools.explore.load_dataset` | Multi-format dataset loader supporting `.csv`, `.tsv`, `.json` (including JSONL), `.xlsx`/`.xls`, and `.parquet`. |
| `tools.explore.profile_columns` | Computes per-column kind (`numeric`/`datetime`/`categorical`/`boolean`), missing count/%, unique count, mean, std, min, median, max, skew, and IQR outlier count. |
| `tools.explore.detect_anomalies` | Flags duplicate rows, constant columns (`unique <= 1`), high-missing columns (`>= 20%`), strongly skewed columns (`|skew| >= 2.0`), and IQR extreme values. |
| `tools.explore.compute_relationships` | Computes Pearson or Spearman correlation matrices across numeric columns and extracts top correlated pairs (`|r| >= 0.5`). |

## Decisions

| Decision | Status | Meaning |
|---|---|---|
| `clean` | `ok` | Dataset imported cleanly with no major structural anomalies, missingness, or extreme skew. |
| `findings` | `ok` / `warning` | Notable anomalies, missing values, skewed distributions, duplicates, or strong correlations found. |
| `empty` | `error` | Dataset has zero rows or zero columns; stops the pipeline. |

## User & Chat Controls

- **UI Controls:** Distribution column picker (`explore_col`), Correlation method (`pearson` / `spearman`), Relationship X & Y pickers (`rel_x`, `rel_y`).
- **Chat Commands:** `"use spearman correlation"`, `"inspect <col>"`, `"compare <col1> and <col2>"`.
