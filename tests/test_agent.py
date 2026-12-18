import hashlib
import json
from types import SimpleNamespace

import pytest

from adcagent.agent.fake import ScriptedClient, _block_text, _block_tool, _response, size_and_propose_script
from adcagent.agent.loop import run_agent
from adcagent.agent.prompts import PROMPT_VERSION, system_prompt, tools
from adcagent.agent.tools import Session
from adcagent.evaluate import grade, load_cases

PINNED = {"3": "c3e111e393d7fd9f"}
IOT = {"signal_bandwidth_hz": 50e3, "dynamic_range_db": 62, "power_budget_w": 20e-6}


def test_prompt_changes_require_a_version_bump():
    digest = hashlib.sha256((system_prompt() + json.dumps(tools(), sort_keys=True)).encode()).hexdigest()[:16]
    assert PINNED.get(PROMPT_VERSION) == digest, "prompt or tools changed: bump PROMPT_VERSION and pin the new hash"


def test_strict_tools_have_closed_schemas():
    for t in tools():
        if t.get("strict"):
            schema = t["input_schema"]
            assert schema["additionalProperties"] is False
            assert set(schema["required"]) == set(schema["properties"]), t["name"]


# ---- tools -------------------------------------------------------------------------------

def _out(session, name, args):
    text, is_error = session.dispatch(name, args)
    return json.loads(text), is_error


def test_missing_spec_is_a_tool_error_telling_the_model_to_ask():
    out, err = _out(Session(), "translate_spec", {"signal_bandwidth_hz": None, "dynamic_range_db": None,
                                                  "application": "ecg"})
    assert err and "Ask the user" in out["error"]


def test_unknown_tool_and_bad_arguments_are_errors_not_crashes():
    s = Session()
    assert _out(s, "apply_design", {})[1]
    assert _out(s, "optimize_design", {"req_id": "req-1"})[1]
    assert len(s.trace) == 2


def test_calculate_tool():
    out, err = _out(Session(), "calculate", {"name": "jitter_snr_db", "args": {"f_in_hz": 100e6, "sigma_j_s": 1e-12}})
    assert not err and out["value"] == pytest.approx(64.0, abs=0.1)
    assert _out(Session(), "calculate", {"name": "nope", "args": {}})[1]
    assert _out(Session(), "calculate", {"name": "jitter_snr_db", "args": {"f_in_hz": 1e6}})[1]


def test_out_of_scope_cannot_be_simulated():
    s = Session()
    req, _ = _out(s, "translate_spec", {"signal_bandwidth_hz": 500e6, "dynamic_range_db": 50})
    out, err = _out(s, "optimize_design", {"req_id": req["req_id"], "method": "nsga2", "budget": 10})
    assert err and "out_of_scope" in out["error"]


def test_propose_rejects_invented_or_mismatched_designs():
    s = Session()
    req, _ = _out(s, "translate_spec", IOT)
    base = {"req_id": req["req_id"], "summary": "", "rationale": [], "risks": [], "known_violations": []}
    out, err = _out(s, "propose_design", {**base, "design_id": "sar-made-up-1"})
    assert err and "propose only designs a tool returned" in out["error"]
    req2, _ = _out(s, "translate_spec", {**IOT, "dynamic_range_db": 50})
    sim, _ = _out(s, "simulate_design", {"req_id": req2["req_id"], "design": {
        "n_bits": 10, "c_unit_ff": 1.0, "switch_w_um": 50, "comp_noise_uv": 100}})
    out, err = _out(s, "propose_design", {**base, "design_id": sim["design_id"]})
    assert err and "sized for" in out["error"]


def test_failing_design_needs_its_violations_listed():
    s = Session()
    req, _ = _out(s, "translate_spec", IOT)
    # far too noisy for 65 dB
    sim, _ = _out(s, "simulate_design", {"req_id": req["req_id"], "design": {
        "n_bits": 8, "c_unit_ff": 0.1, "switch_w_um": 10, "comp_noise_uv": 2000}})
    assert sim["verified_meets_dr"] is False
    base = {"req_id": req["req_id"], "design_id": sim["design_id"], "summary": "", "rationale": [], "risks": []}
    out, err = _out(s, "propose_design", {**base, "known_violations": []})
    assert err and "known_violations" in out["error"]
    out, err = _out(s, "propose_design", {**base, "known_violations": ["DR 15 dB short"]})
    assert not err and out["status"] == "pending_approval"


def test_simulate_design_validates_keys():
    s = Session()
    req, _ = _out(s, "translate_spec", IOT)
    out, err = _out(s, "simulate_design", {"req_id": req["req_id"], "design": {"order": 2}})
    assert err and "invalid sar design" in out["error"]


# ---- loop --------------------------------------------------------------------------------

def test_scripted_run_end_to_end_passes_the_grader():
    client = ScriptedClient(size_and_propose_script(IOT))
    result = run_agent("iot", client=client)
    assert result.stop == "end_turn" and len(result.proposals) == 1
    case = next(c for c in load_cases() if c["id"] == "iot-vibration")
    assert grade(case, result.to_dict())["passed"]


def test_request_shape_uses_fallbacks_adaptive_thinking_and_no_forced_tool_choice():
    client = ScriptedClient([lambda _: _response([_block_text("Which bandwidth?")], "end_turn")])
    run_agent("hi", client=client, effort="low")
    kw = client.calls[0]
    assert kw["model"] == "claude-opus-5-5"
    assert kw["thinking"] == {"type": "adaptive"}
    assert kw["output_config"] == {"effort": "low"}
    assert kw["fallbacks"] == "default" and "server-side-fallback-2026-07-01" in kw["betas"]
    assert "tool_choice" not in kw


def test_tool_errors_go_back_to_the_model_flagged():
    seen = {}

    def step2(results):
        seen["results"] = results
        return _response([_block_text("I need the bandwidth. What is it?")], "end_turn")

    client = ScriptedClient([
        lambda _: _response([_block_tool(1, "translate_spec", {"signal_bandwidth_hz": None,
                                                               "dynamic_range_db": 60})], "tool_use"),
        step2,
    ])
    result = run_agent("x", client=client)
    # messages: [user prompt, assistant tool_use, user tool_result, ...]
    tool_result = client.calls[1]["messages"][2]["content"][0]
    assert tool_result["is_error"] is True and "error" in seen["results"][0]
    assert result.final_text.endswith("?")


def test_refusal_stops_the_loop():
    client = ScriptedClient([lambda _: _response([], "refusal")])
    result = run_agent("x", client=client)
    assert result.stop == "refusal" and result.turns == 1


def test_max_turns_bounds_the_loop():
    looping = [lambda _: _response([_block_tool(9, "calculate", {"name": "enob_from_sndr",
                                                                 "args": {"sndr_db": 60}})], "tool_use")] * 3
    result = run_agent("x", client=ScriptedClient(looping), max_turns=3)
    assert result.stop == "max_turns" and len(result.session.trace) == 3


def test_assistant_content_is_replayed_unchanged():
    thinking = SimpleNamespace(type="thinking", thinking="", signature="sig")
    client = ScriptedClient([
        lambda _: _response([thinking, _block_tool(1, "calculate", {"name": "enob_from_sndr",
                                                                    "args": {"sndr_db": 62}})], "tool_use"),
        lambda _: _response([_block_text("done")], "end_turn"),
    ])
    run_agent("x", client=client)
    assert client.calls[1]["messages"][1]["content"][0] is thinking
