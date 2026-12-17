import pytest

from adcagent.optimize import VERIFY_MARGIN_DB, Problem, hypervolume_2d, optimize, pareto_front
from adcagent.spec import SystemSpec, translate


def test_pareto_front_drops_dominated_points():
    pts = [(1, 5), (2, 2), (3, 3), (5, 1), (2, 2.5)]
    assert sorted(pareto_front(pts)) == [0, 1, 3]


def test_pareto_front_keeps_identical_points():
    assert sorted(pareto_front([(1, 1), (1, 1)])) == [0, 1]


def test_hypervolume_2d_hand_example():
    # staircase of (1,3) and (2,1) against ref (4,4): 3*1 + 2*2 = 7
    assert hypervolume_2d([(1, 3), (2, 1)], (4, 4)) == pytest.approx(7.0)
    assert hypervolume_2d([(5, 5)], (4, 4)) == 0.0
    assert hypervolume_2d([], (4, 4)) == 0.0


def test_hypervolume_ignores_dominated_points():
    assert hypervolume_2d([(1, 3), (2, 1), (3, 3)], (4, 4)) == pytest.approx(7.0)


@pytest.fixture(scope="module")
def iot_problem():
    return Problem(translate(SystemSpec(signal_bandwidth_hz=50e3, dynamic_range_db=62, power_budget_w=20e-6)))


def test_nsga2_returns_only_verified_designs(iot_problem):
    res = optimize(iot_problem, "nsga2", budget=40)
    assert res["pareto"], "expected at least one verified design"
    for d in res["pareto"]:
        assert d["verified_meets_dr"]
        assert d["verified_dr_db"] >= iot_problem.req.required_dr_db + VERIFY_MARGIN_DB
    powers = [d["power_w"] for d in res["pareto"]]
    assert powers == sorted(powers)
    assert len(res["hv_curve"]) == 40
    assert res["hv_curve"] == sorted(res["hv_curve"])  # hypervolume never decreases


def test_unknown_method_rejected(iot_problem):
    with pytest.raises(ValueError):
        optimize(iot_problem, "simulated-annealing", budget=5)


def test_out_of_scope_requirement_cannot_be_optimised():
    req = translate(SystemSpec(signal_bandwidth_hz=500e6, dynamic_range_db=50))
    with pytest.raises(ValueError):
        optimize(Problem(req), "random", budget=5)


@pytest.mark.slow
def test_botorch_runs_and_finds_feasible_designs(iot_problem):
    res = optimize(iot_problem, "botorch", budget=16, n_startup=10)
    assert res["n_feasible"] > 0
