"""Scripted stand-in for the Claude client: drives the real loop and real tools offline.

Used by tests and ``evaluate-agent --check-only`` so the loop, tool dispatch, proposal
checks and grader are exercised without network access or credentials.
"""

from __future__ import annotations

import json
from types import SimpleNamespace


def _block_text(text: str):
    return SimpleNamespace(type="text", text=text)


def _block_tool(i: int, name: str, args: dict):
    return SimpleNamespace(type="tool_use", id=f"toolu_{i:03d}", name=name, input=args)


def _response(content, stop_reason):
    return SimpleNamespace(content=content, stop_reason=stop_reason,
                           usage=SimpleNamespace(input_tokens=0, output_tokens=0))


class ScriptedClient:
    """Each step is a callable(last_tool_results: list[dict]) -> response."""

    def __init__(self, steps):
        self.steps = list(steps)
        self.calls: list[dict] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        last = kwargs["messages"][-1]
        results = []
        if last["role"] == "user" and isinstance(last["content"], list):
            results = [json.loads(r["content"]) for r in last["content"] if r.get("type") == "tool_result"]
        if not self.steps:
            raise AssertionError("scripted client ran out of steps")
        return self.steps.pop(0)(results)


def size_and_propose_script(spec_args: dict, method: str = "nsga2", budget: int = 40):
    """translate -> optimise -> propose the lowest-power verified design -> final answer."""
    full = {k: None for k in ("signal_bandwidth_hz", "dynamic_range_db", "enob", "power_budget_w",
                              "latency_max_s", "clock_jitter_s", "v_fs")} | {"application": ""} | spec_args

    def s1(_):
        return _response([_block_tool(1, "translate_spec", full)], "tool_use")

    def s2(results):
        return _response([_block_tool(2, "optimize_design", {"req_id": results[0]["req_id"], "method": method,
                                                             "budget": budget})], "tool_use")

    def s3(results):
        opt = results[0]
        ok = [d for d in opt["pareto"] if d.get("verified_meets_dr") and d.get("meets_power_budget", True)]
        if not ok:
            return _response([_block_text("No verified design met the spec within budget. Should I widen the search?")],
                             "end_turn")
        best = min(ok, key=lambda d: d["power_w"])
        return _response([_block_tool(3, "propose_design", {
            "req_id": opt["req_id"], "design_id": best["design_id"], "summary": "lowest-power verified design",
            "rationale": [{"parameter": k, "value": str(v), "driven_by": "required DR"}
                          for k, v in best["design"].items()],
            "risks": ["behavioural model, illustrative constants"], "known_violations": []})], "tool_use")

    def s4(results):
        pid = results[0].get("proposal_id", "none") if results else "none"
        return _response([_block_text(f"Proposed design for review: {pid} (pending approval).")], "end_turn")

    return [s1, s2, s3, s4]


SCRIPTED_SPECS = {
    "iot-vibration": {"signal_bandwidth_hz": 50e3, "dynamic_range_db": 62, "power_budget_w": 20e-6},
}


def scripted_run(case_id: str) -> dict:
    from adcagent.agent.loop import run_agent

    client = ScriptedClient(size_and_propose_script(SCRIPTED_SPECS[case_id]))
    return run_agent("scripted", client=client).to_dict()
