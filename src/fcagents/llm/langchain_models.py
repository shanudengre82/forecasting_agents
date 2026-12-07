"""LangChain BaseChatModel wrapper and LCEL prompt helpers around fcagents LLMBackend implementations."""

from __future__ import annotations

from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.prompts import ChatPromptTemplate
from pydantic import ConfigDict, Field

from fcagents.llm.backend import LLMBackend


class FcAgentsChatModel(BaseChatModel):
    """LangChain ``BaseChatModel`` delegating to any ``fcagents.llm.backend.LLMBackend``.

    Preserves ZeroGPU ``@spaces.GPU`` isolation, per-visitor Hugging Face tokens, and
    ``GuardedLLMBackend`` PII/guardrail/observability middleware.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    backend: Any = Field(exclude=True)
    max_new_tokens: int = 120

    @property
    def _llm_type(self) -> str:
        return f"fcagents:{getattr(self.backend, 'name', 'unknown')}"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        # Never expose tokens or secrets in identifying params.
        return {"model_name": getattr(self.backend, "name", "unknown"), "max_new_tokens": self.max_new_tokens}

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        system_parts: list[str] = []
        user_parts: list[str] = []
        for msg in messages:
            content = msg.content if isinstance(msg.content, str) else str(msg.content)
            if isinstance(msg, SystemMessage):
                system_parts.append(content)
            elif isinstance(msg, HumanMessage):
                user_parts.append(content)
            else:
                user_parts.append(content)

        max_tokens = int(kwargs.get("max_new_tokens", self.max_new_tokens))
        text = self.backend.generate("\n".join(system_parts), "\n".join(user_parts), max_new_tokens=max_tokens)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text or ""))])


_PAIR_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "{system}"),
    ("human", "{user}"),
])


def as_chat_model(llm: LLMBackend, *, max_new_tokens: int = 120) -> FcAgentsChatModel:
    """Wrap any ``LLMBackend`` as a LangChain ``BaseChatModel``."""
    return FcAgentsChatModel(backend=llm, max_new_tokens=max_new_tokens)


def invoke_prompt(llm: LLMBackend, system: str, user: str, *, max_new_tokens: int = 120) -> str:
    """Execute a system + user prompt via a LangChain LCEL chain (ChatPromptTemplate | BaseChatModel | StrOutputParser)."""
    chain = _PAIR_PROMPT | as_chat_model(llm, max_new_tokens=max_new_tokens) | StrOutputParser()
    return chain.invoke({"system": system, "user": user})
