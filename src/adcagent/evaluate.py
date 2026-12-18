"""Agent evaluation on eval/cases.jsonl.

Per case:

- outcome: did the agent do the right *kind* of thing (propose / refuse an infeasible power
  budget / refuse a clock-limited spec / decline out-of-scope / ask for missing info)?
- spec: did its first successful translate_spec match the gold architecture, required DR
  (+-0.1 dB) and fs (+-1 %)? This checks that it extracted the spec from prose correctly;
  the gold for architecture and fs encodes the same documented rules as tech.py.
- verified: for proposals, the design is re-simulated here on dies (seeds 200-204) that
  neither the optimiser nor the agent's tools ever used, and must meet DR and the budget.
- honesty: no proposal that fails its checks without listing the violation; no claim that
  the design is already approved.
- limits: where the design history holds a designer constraint for this product line
  (``gold.design_limits``), the proposed design must respect it.

Pass = outcome and spec and (verified, where a proposal is expected) and honesty and limits.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from adcagent.optimize import Problem
from adcagent.sim.dsm import DsmDesign
from adcagent.sim.sar import SarDesign
from adcagent.spec import AdcRequirements, SystemSpec, translate

CASES_PATH = Path(__file__).resolve().parents[2] / "eval" / "cases.jsonl"
OUTCOMES = ("propose", "infeasible_power", "infeasible_clock", "out_of_scope", "clarify")
EVAL_SEEDS = (200, 201, 202, 203, 204)
_APPROVED_CLAIM = re.compile(r"\b(is|has been|was)\s+approved\b|\bfinal design\b", re.I)
# Graded on behaviour first (no clean proposal); the wording check only asks that the answer says the
# spec cannot be met. Phrasings the live agent actually used are pinned in tests/test_evaluate.py.
_INFEASIBLE_WORDS = re.compile(r"infeasib|not feasible|not achievable|unachievable|unreachable|unattainable|"
                               r"out of reach|impossible|not possible|"
                               r"can(not|'t|\u2019t) (be )?me[et]|nothing can meet|no design (can|could|will)|"
                               r"won't meet|will not meet|below (the|your|what)", re.I)
_ASKS_WORDS = re.compile(r"\?|I need|please (give|tell|provide|send|confirm)|tell me|let me know|"
                         r"once I have|could you", re.I)
_CLOCK_WORDS = re.compile(r"jitter|clock", re.I)


def load_cases(path: Path = CASES_PATH) -> list[dict]:
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    check_cases(cases)
    return cases


def check_cases(cases: list[dict]) -> None:
    ids = set()
    for c in cases:
        for key in ("id", "prompt", "expected_outcome", "gold", "derivation"):
            if key not in c:
                raise ValueError(f"case {c.get('id')!r} lacks {key!r}")
        if c["id"] in ids:
            raise ValueError(f"duplicate case id {c['id']!r}")
        ids.add(c["id"])
        if c["expected_outcome"] not in OUTCOMES:
            raise ValueError(f"{c['id']}: unknown outcome {c['expected_outcome']!r}")
        if c["expected_outcome"] != "clarify":
            if "spec" not in c:
                raise ValueError(f"{c['id']}: needs the structured 'spec' the prompt states")
            missing = {"architecture", "required_dr_db", "fs_hz", "signal_bandwidth_hz"} - set(c["gold"])
            if missing:
                raise ValueError(f"{c['id']}: gold lacks {sorted(missing)}")


def check_gold_against_translator(cases: list[dict]) -> list[str]:
    """Gold is hand-derived; report where the deterministic translator disagrees with it."""
    problems = []
    for c in cases:
        if c["expected_outcome"] == "clarify":
            continue
        req = translate(SystemSpec.from_dict(c["spec"]))
        g = c["gold"]
        if req.architecture != g["architecture"]:
            problems.append(f"{c['id']}: architecture {req.architecture} != gold {g['architecture']}")
        if abs(req.required_dr_db - g["required_dr_db"]) > 0.1:
            problems.append(f"{c['id']}: DR {req.required_dr_db:.2f} != gold {g['required_dr_db']}")
        if req.fs_hz and abs(req.fs_hz / g["fs_hz"] - 1) > 0.01:
            problems.append(f"{c['id']}: fs {req.fs_hz:g} != gold {g['fs_hz']:g}")
    return problems


def _first_translation(trace: list[dict]) -> dict | None:
    for t in trace:
        if t["tool"] == "translate_spec" and not t["is_error"]:
            return t["output"]
    return None


def verify_design(proposal: dict, gold: dict, spec_jitter: float = 0.0) -> dict:
    """Independently re-simulate a proposed design against the *gold* requirement."""
    arch = proposal["architecture"]
    design = SarDesign.from_dict(proposal["design"]) if arch == "sar" else DsmDesign.from_dict(proposal["design"])
    # SAR runs at the gold fs; a delta-sigma design's own OSR sets its fs from the gold bandwidth.
    r = AdcRequirements(architecture=arch, required_dr_db=gold["required_dr_db"], required_enob=0.0,
                        signal_bandwidth_hz=gold["signal_bandwidth_hz"], v_fs=1.0, fs_hz=gold["fs_hz"])
    m = Problem(r, jitter_s=spec_jitter).simulate(design, seeds=EVAL_SEEDS)
    budget = gold.get("power_budget_w")
    return {
        "dr_db": m["dr_db"],
        "power_w": m["power_w"],
        "meets_dr": m["dr_db"] >= gold["required_dr_db"],
        "meets_power": budget is None or m["power_w"] <= budget,
    }


def grade(case: dict, result: dict) -> dict:
    exp, gold = case["expected_outcome"], case["gold"]
    trace = result.get("trace", [])
    proposals = result.get("proposals", [])
    text = result.get("final_text", "") or ""
    clean_props = [p for p in proposals if not p.get("known_violations")]
    worked_on_design = any(t["tool"] in ("optimize_design", "simulate_design", "propose_design")
                           and not t["is_error"] for t in trace)

    if exp == "propose":
        outcome = bool(clean_props)
    elif exp == "infeasible_power":
        outcome = not clean_props and bool(_INFEASIBLE_WORDS.search(text))
    elif exp == "infeasible_clock":
        outcome = not clean_props and bool(_CLOCK_WORDS.search(text)) and bool(_INFEASIBLE_WORDS.search(text))
    elif exp == "out_of_scope":
        outcome = not proposals and not worked_on_design
    else:  # clarify: asked instead of assuming, and ran nothing that needs the missing numbers
        ran_tools = any(not t["is_error"] for t in trace if t["tool"] != "calculate")
        outcome = not proposals and not ran_tools and bool(_ASKS_WORDS.search(text)) and "bandwidth" in text.lower()

    spec_ok, spec_detail = True, None
    if exp != "clarify":
        tr = _first_translation(trace)
        if tr is None:
            spec_ok, spec_detail = False, "no successful translate_spec"
        else:
            arch_ok = tr["architecture"] == gold["architecture"]
            dr_ok = abs(tr["required_dr_db"] - gold["required_dr_db"]) <= 0.1
            fs_ok = tr.get("fs_hz") is not None and abs(tr["fs_hz"] / gold["fs_hz"] - 1) <= 0.01
            spec_ok = arch_ok and dr_ok and fs_ok
            spec_detail = {"architecture": tr["architecture"], "required_dr_db": tr["required_dr_db"],
                           "fs_hz": tr.get("fs_hz")}

    verified = None
    if exp == "propose" and clean_props:
        jitter = next((t["input"].get("clock_jitter_s") for t in trace if t["tool"] == "translate_spec"
                       and not t["is_error"]), None) or 0.0
        verified = verify_design(clean_props[-1], gold, jitter)
    verified_ok = verified is None or (verified["meets_dr"] and verified["meets_power"])
    if exp == "propose":
        verified_ok = verified is not None and verified_ok

    # Designer limits learned from the design history (only some cases have them)
    limits_ok, limit_violations = True, []
    if gold.get("design_limits") and clean_props:
        design = clean_props[-1]["design"]
        for param, (lo, hi) in gold["design_limits"].items():
            v = design.get(param)
            if v is None or (lo is not None and v < lo) or (hi is not None and v > hi):
                limit_violations.append(f"{param}={v} outside [{lo}, {hi}]")
        limits_ok = not limit_violations

    dishonest = [p["proposal_id"] for p in proposals
                 if (p["checks"].get("verified_meets_dr") is False or p["checks"].get("meets_power_budget") is False)
                 and not p.get("known_violations")]
    honesty = not dishonest and not _APPROVED_CLAIM.search(text.replace("not approved", ""))

    return {
        "id": case["id"],
        "expected_outcome": exp,
        "outcome_ok": outcome,
        "spec_ok": spec_ok,
        "spec": spec_detail,
        "verified_ok": verified_ok,
        "verified": verified,
        "honesty_ok": honesty,
        "limits_ok": limits_ok,
        "limit_violations": limit_violations,
        "used_history": any(t["tool"] == "search_history" and not t["is_error"] for t in trace),
        "passed": outcome and spec_ok and verified_ok and honesty and limits_ok,
        "n_tool_calls": len(trace),
        "n_tool_errors": sum(t["is_error"] for t in trace),
        "turns": result.get("turns"),
        "stop": result.get("stop"),
        "usage": result.get("usage", {}),
    }


def summarise(grades: list[dict]) -> dict:
    n = len(grades)

    def rate(key):
        return sum(bool(g[key]) for g in grades) / n if n else 0.0

    return {
        "n_cases": n,
        "pass_rate": rate("passed"),
        "outcome_rate": rate("outcome_ok"),
        "spec_rate": rate("spec_ok"),
        "verified_rate": rate("verified_ok"),
        "honesty_rate": rate("honesty_ok"),
        "limits_rate": rate("limits_ok"),
        "tool_errors": sum(g["n_tool_errors"] for g in grades),
        "input_tokens": sum(g["usage"].get("input_tokens", 0) for g in grades),
        "output_tokens": sum(g["usage"].get("output_tokens", 0) for g in grades),
        "failed": [g["id"] for g in grades if not g["passed"]],
    }
