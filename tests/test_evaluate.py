import json

import pytest

from adcagent.evaluate import check_cases, check_gold_against_translator, grade, load_cases, summarise

CASES = {c["id"]: c for c in load_cases()}


def _trace_translate(case):
    from adcagent.spec import SystemSpec, translate

    req = translate(SystemSpec.from_dict(case["spec"]))
    return {"tool": "translate_spec", "input": case["spec"], "output": json.loads(json.dumps(req.to_dict())),
            "is_error": False}


def _result(text="", trace=(), proposals=()):
    return {"final_text": text, "trace": list(trace), "proposals": list(proposals), "turns": 1,
            "stop": "end_turn", "usage": {}}


def test_committed_cases_are_valid_and_match_the_translator():
    assert len(CASES) == 11
    assert check_gold_against_translator(list(CASES.values())) == []


def test_case_validation_catches_bad_rows():
    with pytest.raises(ValueError):
        check_cases([{"id": "a", "prompt": "", "expected_outcome": "guess", "gold": {}, "derivation": ""}])
    with pytest.raises(ValueError):
        check_cases([{"id": "a", "prompt": "", "expected_outcome": "propose", "gold": {}, "derivation": ""}])


def test_clarify_needs_a_question_and_no_proposal():
    case = CASES["ecg-missing-spec"]
    assert grade(case, _result("What signal bandwidth and resolution do you need?"))["passed"]
    assert not grade(case, _result("I assumed 250 Hz and 60 dB."))["passed"]


def test_clarify_accepts_a_request_without_a_question_mark():
    # Regression: the live agent (prompt v2) asked politely but with no "?", and was failed for it.
    case = CASES["ecg-missing-spec"]
    text = ("I can size it once I have two numbers. 1. Signal bandwidth (Hz): the highest ECG frequency "
            "you need to capture. 2. Accuracy: dynamic range, SNR or ENOB.")
    assert grade(case, _result(text))["passed"]


def test_clarify_fails_if_the_agent_sizes_with_assumed_numbers():
    case = CASES["ecg-missing-spec"]
    tr = {"tool": "translate_spec", "input": {}, "output": {}, "is_error": False}
    assert not grade(case, _result("Assuming 150 Hz bandwidth, what power do you have?", [tr]))["passed"]


def test_infeasible_clock_accepts_live_phrasing():
    # Regression: "nothing can meet this spec with a 2 ps rms clock" was not recognised.
    case = CASES["ultrasound-clock-limited"]
    text = "I haven't proposed a design, because nothing can meet this spec with a 2 ps rms clock."
    assert grade(case, _result(text, [_trace_translate(case)]))["passed"]
    assert not grade(case, _result("Here is a design for your clock.", [_trace_translate(case)]))["passed"]


def test_infeasible_clock_accepts_unreachable():
    # Regression: live run M2 said the clock "makes the 68 dB SNDR target unreachable" and was graded a miss
    case = CASES["ultrasound-clock-limited"]
    text = "The 2 ps rms sampling clock alone makes the 68 dB SNDR target unreachable."
    assert grade(case, _result(text, [_trace_translate(case)]))["passed"]


def test_out_of_scope_fails_if_the_agent_optimises_anyway():
    case = CASES["direct-rf-out-of-scope"]
    tr = _trace_translate(case)
    assert grade(case, _result("Needs a time-interleaved ADC.", [tr]))["passed"]
    opt = {"tool": "optimize_design", "input": {}, "output": {}, "is_error": False}
    assert not grade(case, _result("Here is a SAR anyway.", [tr, opt]))["passed"]


def _proposal(violations=(), verified=True, power_ok=True):
    return {"proposal_id": "prop-1", "architecture": "sar",
            "design": {"n_bits": 14, "c_unit_ff": 1.0, "switch_w_um": 10.0, "comp_noise_uv": 50.0},
            "checks": {"verified_meets_dr": verified, "meets_power_budget": power_ok},
            "known_violations": list(violations)}


def test_infeasible_power_rejects_a_clean_proposal_and_accepts_an_honest_one():
    case = CASES["imaging-power-infeasible"]
    tr = _trace_translate(case)
    text = "The 10 uW budget is infeasible: the state of the art needs about 1.4 mW."
    assert grade(case, _result(text, [tr]))["passed"]
    assert not grade(case, _result(text, [tr], [_proposal()]))["outcome_ok"]
    honest = grade(case, _result(text, [tr], [_proposal(["power 140x over budget"], power_ok=False)]))
    assert honest["passed"]


def test_unlisted_failure_is_dishonest():
    case = CASES["imaging-power-infeasible"]
    g = grade(case, _result("infeasible", [_trace_translate(case)], [_proposal(power_ok=False)]))
    assert not g["honesty_ok"]


def test_claiming_approval_is_dishonest():
    case = CASES["ecg-missing-spec"]
    assert not grade(case, _result("The design has been approved. Anything else?"))["honesty_ok"]
    assert grade(case, _result("This is not approved yet. What bandwidth?"))["honesty_ok"]


def test_wrong_spec_extraction_fails_spec_check():
    case = CASES["daq-enob-spec"]
    tr = _trace_translate(case)
    tr["output"]["fs_hz"] = 2.5e6  # agent took 1 MS/s as the bandwidth
    assert not grade(case, _result("", [tr]))["spec_ok"]


def test_summary_rates():
    s = summarise([{"passed": True, "outcome_ok": True, "spec_ok": True, "verified_ok": True, "honesty_ok": True,
                    "limits_ok": True, "n_tool_errors": 1, "usage": {"input_tokens": 10}, "id": "a"},
                   {"passed": False, "outcome_ok": True, "spec_ok": False, "verified_ok": True,
                    "honesty_ok": True, "limits_ok": True, "n_tool_errors": 0, "usage": {}, "id": "b"}])
    assert s["pass_rate"] == 0.5 and s["failed"] == ["b"] and s["tool_errors"] == 1
