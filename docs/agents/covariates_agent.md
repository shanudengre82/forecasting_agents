# Covariates Agent

- **Class:** `CovariatesAgent` (`src/fcagents/agents/covariates_agent.py`)
- **Stage / Page:** `2. Data` (`data`)
- **LangGraph Node ID:** `covariates`
- **Execution Scope:** Whole dataset (`per_series = False`)
- **Runs When:** After `TargetAgent` creates `state.children`.

## Definition & Purpose

Classifies every non-time, non-ID, non-target column into a forecasting covariate role:
- **Future covariates** (known in advance: populated on forecast-horizon rows, calendar features, or planned columns like prices/promotions),
- **Past covariates** (observed only up to the present),
- **Static covariates** (constant within each series ID), or
- **Ignored** (ID-like, constant globally, or mostly empty).

## Main Functions

| Method | Behavior |
|---|---|
| `applies(state)` | Skips if `state.children` is empty. |
| `run_tools(state)` | Collects non-target/non-time/non-ID columns, calls `classify_covariates()` applying `state.covariate_overrides`, and writes active roles to `state.covariate_roles`. |
| `decide(facts)` | Returns `found` (`ok`) when at least one past, future, or static covariate is identified, or `none` (`ok`) otherwise. |
| `prompt_facts(facts)` | Sends role lists, `n_horizon_rows`, and up to 10 column classification reasons to the LangChain LCEL explanation prompt. |

## Tools Relied On

| Tool | Role |
|---|---|
| `tools.covariates.classify_covariates` | Inspects horizon-row coverage, per-series constancy, missingness, and name hints to assign `past`, `future`, `static`, or `ignore`. |
| `tools.covariates.covariate_frame` | Aligns classified covariates to each series' resampled/filled grid and forecast horizon during CSV export (`Session.export_frame()`). |
| `tools.time_index.detect_time_column` | Identifies secondary date columns so they can be classified appropriately. |

## Decisions

| Decision | Status | Meaning |
|---|---|---|
| `found` | `ok` | At least one column can be used as a past, future, or static covariate. |
| `none` | `ok` | No other usable columns; models rely on target history (and holiday covariates). |

## User & Chat Controls

- **UI Controls:** Editable `Covariates` table on `2. Data` allowing per-column role overrides (`past` / `future` / `static` / `ignore`).
