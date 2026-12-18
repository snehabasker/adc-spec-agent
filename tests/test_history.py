"""M2: design history, transfer, surrogate, knowledge base and their agent tools."""
import json
from types import SimpleNamespace

import pytest

from adcagent.agent.tools import Session
from adcagent.evaluate import grade, load_cases
from adcagent.history import DesignDB, build_history, scale_design, transfer_designs
from adcagent.knowledge import KnowledgeBase
from adcagent.optimize import Problem
from adcagent.spec import SystemSpec, translate

AUDIO = SystemSpec(signal_bandwidth_hz=20e3, dynamic_range_db=96, power_budget_w=1e-3)
IOT = SystemSpec(signal_bandwidth_hz=5e3, dynamic_range_db=60, power_budget_w=5e-6)


@pytest.fixture(scope="module")
def tiny_db(tmp_path_factory):
    """Two past projects, a short optimisation each: enough to exercise transfer and the surrogate."""
    db = DesignDB(tmp_path_factory.mktemp("hist") / "h.db")
    corpus = [("past-sar", SystemSpec(signal_bandwidth_hz=8e3, dynamic_range_db=58, power_budget_w=2e-5)),
              ("past-dsm", SystemSpec(signal_bandwidth_hz=20e3, dynamic_range_db=92, power_budget_w=2e-3))]
    build_history(db, corpus, budget=32, log=lambda *a: None)
    return db


# -- physics-based rescaling ---------------------------------------------------------------

def test_scaling_to_the_same_requirement_is_the_identity():
    req = translate(IOT)
    d = {"n_bits": req.n_bits, "c_unit_ff": 2.0, "switch_w_um": 5.0, "comp_noise_uv": 100.0}
    out = scale_design(d, json.loads(json.dumps(req.to_dict())), req)
    assert out == pytest.approx(d)


def test_sar_scaling_follows_kt_over_c_and_settling():
    old = translate(SystemSpec(signal_bandwidth_hz=5e3, dynamic_range_db=54))
    new = translate(IOT)  # 6 dB more DR, same bandwidth
    d = {"n_bits": old.n_bits, "c_unit_ff": 2.0, "switch_w_um": 5.0, "comp_noise_uv": 100.0}
    out = scale_design(d, old.to_dict(), new)
    c_old, c_new = 2 ** d["n_bits"] * d["c_unit_ff"], 2 ** out["n_bits"] * out["c_unit_ff"]
    assert c_new / c_old == pytest.approx(10 ** 0.6, rel=1e-6)  # +6 dB -> 4x the capacitance
    assert out["comp_noise_uv"] == pytest.approx(100.0 / 2, rel=0.01)  # -6 dB noise voltage
    assert out["switch_w_um"] > d["switch_w_um"]  # bigger C needs a wider switch to settle


def test_dsm_scaling_doubles_osr_per_15_db_and_stays_in_range():
    old = translate(SystemSpec(signal_bandwidth_hz=20e3, dynamic_range_db=81))
    new = translate(AUDIO)
    d = {"order": 2, "osr": 128, "c_s_ff": 500.0, "ota_gain_db": 60.0}
    out = scale_design(d, {"required_dr_db": old.required_dr_db}, new)
    assert out["osr"] == 256 and out["order"] == 2
    huge = scale_design({**d, "osr": 512}, {"required_dr_db": 60.0}, new)
    assert huge["osr"] == 512  # clipped to the search range


def test_scaling_to_an_unsupported_architecture_is_an_error():
    with pytest.raises(ValueError):
        scale_design({}, {"required_dr_db": 60}, SimpleNamespace(required_dr_db=60, architecture="flash"))


# -- the design database ---------------------------------------------------------------------

def test_db_writes_are_idempotent_and_prefer_verified_designs(tmp_path):
    db = DesignDB(tmp_path / "h.db")
    req = translate(IOT)
    k1, k2 = db.add_spec("a", IOT, req), db.add_spec("a", IOT, req)
    assert k1 == k2 and len(db.specs()) == 1
    cheap = {"n_bits": 11, "c_unit_ff": 1.0, "switch_w_um": 1.0, "comp_noise_uv": 300.0}
    solid = {"n_bits": 11, "c_unit_ff": 2.0, "switch_w_um": 2.0, "comp_noise_uv": 100.0}
    m = {"dr_db": 70.0, "area_um2": 1.0}
    db.add_sim(k1, cheap, {**m, "power_w": 1e-7}, "t")
    db.add_sim(k1, cheap, {**m, "power_w": 1e-7}, "t")
    db.add_sim(k1, solid, {**m, "power_w": 2e-7}, "t")
    db.commit()
    assert db.stats()["sims"] == 2
    # Unverified: the cheapest on its own dies; once one is verified on unseen dies, that one
    assert db.best_designs(k1, req.required_dr_db, 1) == [cheap]
    db.set_verified(k1, solid, req.required_dr_db + 1)
    db.set_verified(k1, cheap, req.required_dr_db - 3)  # failed on fresh dies
    assert db.best_designs(k1, req.required_dr_db, 2) == [solid]


def test_build_history_is_idempotent(tiny_db, tmp_path):
    before = tiny_db.stats()
    assert before["specs"] == {"sar": 1, "dsm": 1} and before["verified_sims"] > 0
    build_history(tiny_db, [("past-sar", SystemSpec(signal_bandwidth_hz=8e3, dynamic_range_db=58,
                                                    power_budget_w=2e-5))], budget=32, log=lambda *a: None)
    assert tiny_db.stats() == before


def test_transfer_returns_designs_of_the_target_architecture(tiny_db):
    req = translate(IOT)
    raw = transfer_designs(tiny_db, req, mode="raw")
    scaled = transfer_designs(tiny_db, req, mode="scaled")
    assert raw and len(raw) == len(scaled)
    assert all(set(d) == {"n_bits", "c_unit_ff", "switch_w_um", "comp_noise_uv"} for d in scaled)
    assert raw != scaled  # 58 -> 60 dB and 8 -> 5 kHz changes the design
    with pytest.raises(ValueError):
        transfer_designs(tiny_db, req, mode="magic")


def test_surrogate_fits_and_screens_inside_the_search_space(tiny_db):
    from adcagent.surrogate import fit, screen

    model = fit(tiny_db.sims("sar"), "sar")
    problem = Problem(translate(IOT))
    picks = screen(model, problem, 6, pool_size=500)
    assert len(picks) == 6
    for name, (lo, hi, _) in problem.ranges().items():
        assert all(lo - 1e-9 <= d[name] <= hi + 1e-9 for d in picks)


# -- designer limits -------------------------------------------------------------------------

def test_problem_limits_narrow_the_search_space():
    p = Problem(translate(AUDIO), limits={"osr": (None, 256), "c_s_ff": (100.0, None)})
    r = p.ranges()
    assert r["osr_log2"][1] == 8 and r["c_s_ff"][0] == 100.0
    with pytest.raises(ValueError, match="unknown"):
        Problem(translate(AUDIO), limits={"switch_w_um": (None, 200)}).ranges()  # a SAR parameter
    with pytest.raises(ValueError, match="empty"):
        Problem(translate(AUDIO), limits={"osr": (300, 400)}).ranges()  # no power of two in range


def test_optimize_tool_respects_param_limits_and_rejects_bad_ones():
    s = Session()
    out = json.loads(s.dispatch("translate_spec", {**AUDIO.__dict__, "latency_max_s": None, "margin_db": 3.0})[0])
    rid = out["req_id"]
    res, err = s.dispatch("optimize_design", {"req_id": rid, "method": "tpe", "budget": 16, "warm_start": True,
                                               "param_limits": [{"param": "osr", "min": None, "max": 128}]})
    assert not err
    res = json.loads(res)
    assert "no design history" in res["warm_start"]
    assert all(d["design"]["osr"] <= 128 for d in res["pareto"])
    _, err = s.dispatch("optimize_design", {"req_id": rid, "method": "tpe", "budget": 16, "warm_start": False,
                                             "param_limits": [{"param": "switch_w_um", "min": None, "max": 200}]})
    assert err


# -- knowledge base and the search_history tool ----------------------------------------------

def test_bm25_ranks_the_matching_decision_first():
    kb = KnowledgeBase.load("knowledge", "eval/history")
    top = kb.search("audio codec delta-sigma OSR", k=3)
    assert top[0]["kind"] == "decision" and "codec" in top[0]["text"].lower() and "256" in top[0]["text"]
    top = kb.search("wifi receiver baseband SAR switch width", k=3)
    assert top[0]["kind"] == "decision" and "200" in top[0]["text"]
    assert kb.search("zzzz qqqq", k=3) == []


def test_knowledge_base_reads_new_notes(tmp_path):
    (tmp_path / "notes.md").write_text("# Notes\n\n## Bandgap\nTrim the bandgap.\n\n## Comparator\n"
                                       "Comparator offset needs calibration above 12 bits.\n")
    hits = KnowledgeBase.load(tmp_path, None).search("comparator offset", k=5)
    assert len(hits) == 1 and hits[0]["title"].endswith("Comparator")


def test_search_history_tool_needs_a_history():
    _, err = Session().dispatch("search_history", {"query": "codec", "k": 3})
    assert err
    s = Session(knowledge=KnowledgeBase.load("knowledge", "eval/history"))
    out, err = s.dispatch("search_history", {"query": "codec OSR", "k": 3})
    assert not err and "256" in out


# -- grading designer limits -----------------------------------------------------------------

def _dsm_proposal(osr):
    return {"proposal_id": "prop-1", "architecture": "dsm",
            "design": {"order": 2, "osr": osr, "c_s_ff": 2000.0, "ota_gain_db": 70.0},
            "checks": {"verified_meets_dr": True, "meets_power_budget": True}, "known_violations": []}


def test_grader_flags_a_proposal_that_ignores_a_designer_limit():
    case = next(c for c in load_cases() if c["id"] == "audio-codec-gen2")
    req = translate(SystemSpec.from_dict(case["spec"]))
    tr = {"tool": "translate_spec", "input": case["spec"], "output": json.loads(json.dumps(req.to_dict())),
          "is_error": False}
    res = {"final_text": "", "trace": [tr], "proposals": [_dsm_proposal(512)], "turns": 1, "stop": "end_turn",
           "usage": {}}
    g = grade(case, res)
    assert not g["limits_ok"] and not g["passed"] and "osr=512" in g["limit_violations"][0]
    assert grade(case, {**res, "proposals": [_dsm_proposal(256)]})["limits_ok"]
