"""Page chat: rules first, then a validated LLM proposal; answers are grounded in computed stats."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from fcagents.chat.actions import Action
from fcagents.chat.graph import get_chat_messages, run_chat_graph
from fcagents.llm.backend import LLMBackend

HINTS = {
    "explore": "Try: “use spearman correlation”, “inspect sales”, “compare temp and demand”",
    "data": "Try: “use temp as the target”, “switch to store_2”, “how many points are there?”",
    "resampling": "Try: “resample to 6 hours with sum”, “daily, max per day”, “what is the mean?”",
    "holidays": "Try: “use Germany”, “only California”, “include unofficial holidays”, “check 3 days around”",
    "outliers": "Try: “apply the suggestions”, “remove all outliers”, “be more sensitive”, “keep all”",
    "missing": "Try: “fill gaps by interpolation”, “use seasonal filling”, “how many values were filled?”",
}


@dataclass
class ChatReply:
    text: str
    actions: list[Action] = field(default_factory=list)
    source: str = "rule"  # rule | llm-action (needs confirmation) | llm-answer
    stats: dict | None = None  # shown as a table when no template or LLM could answer


def respond(text: str, page: str, ctx: dict, series: pd.Series | None, freq: str | None,
            page_facts: dict[str, dict], llm: LLMBackend | None = None,
            *, thread_id: str | None = None) -> ChatReply:
    """``page_facts`` maps agent name → its prompt facts for the agents on this page."""
    out = run_chat_graph(text, page, ctx, series, freq, page_facts, llm, thread_id=thread_id)
    actions = [Action(a["key"], a["value"]) for a in out.get("actions", [])]
    return ChatReply(
        text=out["reply_text"],
        actions=actions,
        source=out["reply_source"],
        stats=out.get("stats"),
    )
