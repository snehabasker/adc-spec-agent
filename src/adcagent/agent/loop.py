"""Manual tool-use loop on the Claude Messages API.

A manual loop (not the SDK tool runner) because the run must stop at a proposal for human
approval, every tool call is traced, and tests drive it with a scripted fake client.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from adcagent.agent.prompts import PROMPT_VERSION, system_prompt, tools
from adcagent.agent.tools import Session

MODEL = os.environ.get("ADCAGENT_MODEL", "claude-opus-5-5")
EFFORT = os.environ.get("ADCAGENT_EFFORT", "medium")
MAX_TURNS = 16
FALLBACK_BETA = "server-side-fallback-2026-07-01"


@dataclass
class AgentResult:
    final_text: str
    session: Session
    stop: str  # end_turn | max_turns | refusal | max_tokens
    turns: int
    usage: dict = field(default_factory=lambda: {"input_tokens": 0, "output_tokens": 0})
    model: str = MODEL
    prompt_version: str = PROMPT_VERSION

    @property
    def proposals(self) -> list[dict]:
        return self.session.proposals

    def to_dict(self) -> dict:
        return {
            "final_text": self.final_text,
            "stop": self.stop,
            "turns": self.turns,
            "usage": self.usage,
            "model": self.model,
            "prompt_version": self.prompt_version,
            "proposals": self.session.proposals,
            "trace": self.session.trace,
        }


def make_client():
    import anthropic

    return anthropic.Anthropic()


def run_agent(prompt: str, client=None, session: Session | None = None, model: str = MODEL,
              effort: str = EFFORT, max_turns: int = MAX_TURNS, on_tool=None) -> AgentResult:
    client = client or make_client()
    session = session or Session()
    messages: list[dict] = [{"role": "user", "content": prompt}]
    usage = {"input_tokens": 0, "output_tokens": 0}
    final_text, stop = "", "max_turns"
    with_history = session.knowledge is not None  # the history tool and guidance only when there is history
    system, tool_defs = system_prompt(with_history), tools(with_history)

    for turn in range(1, max_turns + 1):
        response = client.beta.messages.create(
            model=model,
            max_tokens=16000,
            system=system,
            tools=tool_defs,
            messages=messages,
            thinking={"type": "adaptive"},
            output_config={"effort": effort},
            betas=[FALLBACK_BETA],
            fallbacks="default",
        )
        usage["input_tokens"] += getattr(response.usage, "input_tokens", 0) or 0
        usage["output_tokens"] += getattr(response.usage, "output_tokens", 0) or 0
        text = "".join(b.text for b in response.content if b.type == "text")

        if response.stop_reason in ("refusal", "max_tokens"):
            return AgentResult(text, session, response.stop_reason, turn, usage, model)

        # Keep the full content (thinking blocks included) so the conversation replays unchanged.
        messages.append({"role": "assistant", "content": response.content})
        tool_uses = [b for b in response.content if b.type == "tool_use"]
        if not tool_uses:
            final_text, stop = text, "end_turn"
            return AgentResult(final_text, session, stop, turn, usage, model)

        results = []
        for block in tool_uses:
            args = block.input if isinstance(block.input, dict) else json.loads(block.input)
            out, is_error = session.dispatch(block.name, args)
            if on_tool:
                on_tool(block.name, args, out, is_error)
            results.append({"type": "tool_result", "tool_use_id": block.id, "content": out,
                            "is_error": is_error})
        messages.append({"role": "user", "content": results})

    return AgentResult(final_text, session, stop, max_turns, usage, model)
