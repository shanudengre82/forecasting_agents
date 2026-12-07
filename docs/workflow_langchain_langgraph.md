# Workflow Architecture: LangChain, LangGraph, Chat Sessions & Memory

`fcagents` combines **deterministic forecasting tools** (`pandas`/`numpy`) with **LangChain** (`langchain-core`) for unified LLM invocation and **LangGraph** (`langgraph`, `langgraph-checkpoint-sqlite`) for stateful pipeline orchestration, chat routing, and checkpointed conversation memory.

---

## 1. How LangChain Helps Design the Workflow

### Unified Chat Model Interface (`src/fcagents/llm/langchain_models.py`)
`fcagents` supports four distinct LLM execution environments (`TransformersBackend` CPU local, `LocalServerBackend` Ollama/vLLM/LM Studio, `InferenceAPIBackend` Hugging Face Inference Providers with the visitor's own token, and `ZeroGPUBackend` on HF ZeroGPU Spaces), plus `GuardedLLMBackend` middleware.

`FcAgentsChatModel(BaseChatModel)` wraps **any** `LLMBackend` as a standard LangChain chat model:
- Preserves **ZeroGPU `@spaces.GPU`** decorators and **per-visitor token isolation** (`backend` is excluded from Pydantic serialization, and `_identifying_params` never exposes credentials).
- Lets every prompt in the codebase run through a single composable **LCEL chain**:
  ```python
  _PAIR_PROMPT = ChatPromptTemplate.from_messages([
      ("system", "{system}"),
      ("human", "{user}"),
  ])
  chain = _PAIR_PROMPT | as_chat_model(llm, max_new_tokens=max_new_tokens) | StrOutputParser()
  ```
- Used consistently across:
  - **Single-series agent explanations** (`src/fcagents/core/agent.py`)
  - **Multi-series combined explanations** (`src/fcagents/core/multi.py`)
  - **Chat action routing** (`src/fcagents/chat/llm_router.py`), combined with **Pydantic schema validation** (`RouterProposal(BaseModel)`) so even tiny 0.5B models can only propose well-typed, allowed actions
  - **Stats-grounded chat Q&A** (`src/fcagents/chat/qa.py`)

### Guardrails & Backend-Agnostic Observability Composition
Every active backend is wrapped via `wrap_llm()` (`src/fcagents/guardrails/wrapper.py`) before entering LangChain chains:
1. **PII Redaction (`guardrails/pii.py`)**: Masks emails, phones, SSNs, Luhn-valid credit cards, IPs, mod-97 IBANs, and API secrets *before* text reaches either the LLM or any tracing backend.
2. **Input & Output Guardrails (`guardrails/checks.py`, `guardrails/nemo.py`)**: Enforces length caps, prompt-injection/jailbreak blocking, chat topic scoping, system-prompt leakage detection, and optional **NVIDIA NeMo Guardrails** Colang flows.
3. **Pluggable Observability (`observability/`)**: Uses a backend-agnostic `Tracer` protocol (`NullTracer` by default—zero overhead and no dashboard UI when unconfigured; optional `LangfuseTracer` activates only when `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are set and the optional `observability` extra is installed).

---

## 2. How LangGraph Helps Design the Workflow

`fcagents` uses **two compiled LangGraph `StateGraph`s** to separate data-pipeline execution from interactive user chat.

### A. Pipeline `StateGraph` (`src/fcagents/core/graph.py` & `src/fcagents/orchestrator.py`)

Each pipeline stage (`explore`, `data`, `resampling`, `holidays`, `outliers`, `missing`) is compiled into a `StateGraph(StageGraphState)` where every agent is an explicit graph node and results accumulate via an `Annotated[list[AgentResult], operator.add]` reducer:

```mermaid
flowchart LR
  S(["START"]) --> E["exploration"] --> TI["time_index"] --> T["target"] --> C["covariates"] --> R["regularity"]
  R --> RS["resampling"] --> F["frequency"] --> H["holidays"] --> O["outliers"] --> M["missing_values"] --> E2(["END"])
```

- **Per-stage execution (`get_stage_graph(stage)`)**: Allows Gradio tabs to re-run only the active stage when a user changes a control, while `stream_stage()` uses `graph.stream(..., stream_mode="updates")` to yield `(AgentResult, PipelineState)` incrementally as each agent node completes.
- **Full-pipeline graph (`get_pipeline_graph()`)**: Exposes the complete end-to-end compiled graph for inspection (`get_pipeline_graph().get_graph().draw_mermaid()`) and programmatic runs.
- **Deterministic stop routing (`_route`)**: If an agent returns `error` (e.g., empty file, no time column) or `too_few_points`, downstream nodes automatically emit `skipped(agent, reason)` without invoking the LLM.

### B. Chat `StateGraph` (`src/fcagents/chat/graph.py`)

Interactive page chat is modeled as a **5-node LangGraph `StateGraph`** with explicit `conditional_edges` and LangGraph's `add_messages` reducer:

```mermaid
flowchart TD
  CS(["START"]) --> GI["guardrail_input<br/>(PII redaction + safety/topic check)"]
  GI -- "blocked" --> CE1(["END · source='guardrail'"])
  GI -- "allowed" --> PR["parse_rules<br/>(deterministic command parser)"]
  PR -- "actions or errors" --> CE2(["END · source='rule'"])
  PR -- "command + LLM available" --> RL["route_llm<br/>(LCEL + Pydantic RouterProposal)"]
  PR -- "question or no LLM" --> AT["answer_template<br/>(deterministic stats templates)"]
  RL -- "validated proposal" --> CE3(["END · source='llm-action' (await Apply)"])
  RL -- "none" --> AT
  AT -- "matched" --> CE4(["END · source='rule'"])
  AT -- "unmatched" --> AL["answer_llm<br/>(LCEL grounded Q&A / stats fallback)"] --> CE5(["END · source='llm-answer'"])
```

- **Clean state/runtime boundary**: Heavy or non-serializable objects (`pd.Series`, `LLMBackend`, `page_facts`) are passed via LangGraph `config["configurable"]`, while `ChatGraphState` holds only lightweight JSON/msgpack-serializable fields and `messages: Annotated[list[BaseMessage], add_messages]`. This ensures both `MemorySaver` and `SqliteSaver` checkpoint cleanly without bloating storage.

---

## 3. How a User Chat Session Works

1. **Per-visitor session isolation**: In `src/fcagents/webui.py`, `gr.State(lambda: Session())` creates an isolated `Session` object (`src/fcagents/session.py`) per browser visitor, complete with a unique `session_id` (UUID4 hex).
2. **Sending a message (`Session.send(stage, text)`)**:
   - Ensures the active stage's agents have run (`ensure_stage(stage)`) so `series_stats` and `page_facts` are fresh.
   - Redacts PII from the user message before recording it in UI history or tracing spans.
   - Invokes `respond(..., thread_id=f"{self.session_id}:{stage}")`, which runs the compiled LangGraph chat `StateGraph` under that session-and-stage `thread_id`.
3. **Applying or confirming changes**:
   - **Rule commands (`source="rule"`)**: Applied immediately via `Session.apply(actions, ctx)`, updating `Session.prefs` and triggering a re-run of affected stages.
   - **LLM proposals (`source="llm-action"`)**: Stored in `Session.pending[stage]` until the user clicks **Apply** or **Dismiss** (`Session.resolve(stage, accept)`).
   - **Guardrail blocks (`source="guardrail"`)**: Returned immediately with a safe explanation; no LLM call is made.

---

## 4. Short-Term vs. Long-Term Memory

`fcagents` separates **working (short-term) memory** from **persistent (long-term) memory** via `Session`, `PipelineState`, and LangGraph checkpointers (`src/fcagents/core/checkpointer.py`).

### Short-Term (In-Session / Working) Memory

| Store | Location | Scope & Lifetime | What It Holds |
|---|---|---|---|
| **LangGraph `MemorySaver`** (default) | `core/checkpointer.py` | Process RAM, keyed by `thread_id = "{session_id}:{stage}"` | Checkpointed `ChatGraphState` and `messages` (`HumanMessage` / `AIMessage` history via `add_messages`). |
| **`Session.chat`** | `session.py` | Browser session RAM; resets on new dataset (`set_data()`) | Per-stage UI chat transcript (`role`, PII-redacted `content`, `source`, optional `stats`). |
| **`Session.pending`** | `session.py` | Current stage turn; cleared on Apply/Dismiss or next message | Unconfirmed LLM-proposed `Action`s awaiting human-in-the-loop confirmation. |
| **`Session.prefs`** | `session.py` | Browser session RAM across all tabs; resets on new dataset | Active user settings (`corr_method`, `time_col`, `targets`, `resample_freq`, `holiday_*`, `outlier_*`, `fill_method`, etc.). |
| **`Session.stages`** | `session.py` | Memoized per `(upstream_key, stage_prefs, llm.name)` | Cached `(key, results, PipelineState)` so switching tabs does not recompute unchanged stages. |
| **`PipelineState`** | `core/state.py` | Forked per stage run | Blackboard holding `findings`, `children` (per-series states), `covariate_roles`, `protected_index`, `horizon_rows`. |

> **Why LLM prompts stay grounded per turn:** Even though LangGraph checkpoints the full `BaseMessage` conversation history per `thread_id` (accessible via `Session.checkpoint_messages(stage)`), the `route_llm` and `answer_llm` nodes intentionally feed only the current sanitized user query plus fresh `series_stats` and `page_facts` into the LLM. This prevents tiny local models (0.5B) from drifting or hallucinating stale numbers from earlier turns.

### Long-Term (Cross-Session / Persistent) Memory

By default, `fcagents` is **privacy-first and stateless across browser refreshes**: raw uploaded datasets, chat transcripts, and visitor Hugging Face tokens are **never** written to disk.

When persistence is desired, three clean mechanisms are supported:

| Persistence Mechanism | How to Enable | What Is Persisted |
|---|---|---|
| **LangGraph `SqliteSaver` Checkpointer** | Set `FCAGENTS_CHECKPOINT_DB=/path/to/checkpoints.db` | Persists LangGraph chat `StateGraph` checkpoints and `BaseMessage` conversation history across app restarts per `thread_id`. |
| **Opt-In Observability Traces** | Set `LANGFUSE_PUBLIC_KEY` & `LANGFUSE_SECRET_KEY` (or plug in a custom `Tracer` via `observability.set_tracer()`) | PII-redacted spans, generations, and guardrail scores grouped by `Session.session_id`. |
| **Downloaded Pipeline Artifacts** | Click Download buttons on `4. Holidays` or `6. Missing values` | `prepared_series.csv` (all series + covariates + horizon rows) and `holiday_covariates_*.csv`. |
| **Model Weights Cache** | Automatic (`~/.cache/huggingface` or Docker `hf-cache` volume) | Public Hugging Face model weights only (no user data or credentials). |
