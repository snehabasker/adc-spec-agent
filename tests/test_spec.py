import pytest

from adcagent.evaluate import load_cases
from adcagent.spec import SpecError, SystemSpec, translate

SPEC_CASES = [c for c in load_cases() if "spec" in c]


@pytest.mark.parametrize("case", SPEC_CASES, ids=[c["id"] for c in SPEC_CASES])
def test_translator_matches_hand_derived_gold(case):
    req = translate(SystemSpec.from_dict(case["spec"]))
    gold = case["gold"]
    assert req.architecture == gold["architecture"]
    assert req.required_dr_db == pytest.approx(gold["required_dr_db"], abs=0.1)
    assert req.fs_hz == pytest.approx(gold["fs_hz"], rel=0.01)


def test_every_derived_number_names_what_drove_it():
    req = translate(SystemSpec(signal_bandwidth_hz=50e3, dynamic_range_db=62, power_budget_w=20e-6))
    assert len(req.derivation) >= 8
    assert all(step.formula and step.driven_by for step in req.derivation)


@pytest.mark.parametrize("kwargs", [
    {"dynamic_range_db": 60},
    {"signal_bandwidth_hz": 1e6},
    {"signal_bandwidth_hz": -5, "dynamic_range_db": 60},
    {"signal_bandwidth_hz": 1e6, "dynamic_range_db": 60, "power_budget_w": 0},
])
def test_incomplete_or_invalid_spec_raises(kwargs):
    with pytest.raises(SpecError):
        translate(SystemSpec(**kwargs))


def test_latency_excludes_delta_sigma():
    free = translate(SystemSpec(signal_bandwidth_hz=100e3, dynamic_range_db=84))
    tight = translate(SystemSpec(signal_bandwidth_hz=100e3, dynamic_range_db=84, latency_max_s=2e-6))
    assert free.architecture == "dsm"
    assert tight.architecture == "sar"
    assert any("latency" in w for w in tight.warnings)


def test_sar_conversion_latency_is_enforced():
    # Regression: the 2 us limit excluded delta-sigma but was never applied to the SAR itself,
    # which at the Nyquist rate (250 kS/s) takes 4 us per conversion. Found by the live agent eval.
    req = translate(SystemSpec(signal_bandwidth_hz=100e3, dynamic_range_db=84, latency_max_s=2e-6))
    assert req.latency_s <= 2e-6
    assert req.fs_hz == pytest.approx(500e3)
    assert any("forces fs up" in w for w in req.warnings)
    free = translate(SystemSpec(signal_bandwidth_hz=100e3, dynamic_range_db=70))
    assert free.fs_hz == pytest.approx(250e3)


def test_enob_beyond_sar_without_delta_sigma_is_out_of_scope():
    req = translate(SystemSpec(signal_bandwidth_hz=100e3, dynamic_range_db=95, latency_max_s=1e-6))
    assert req.architecture == "out_of_scope"


def test_unreachable_delta_sigma_resolution_is_out_of_scope():
    # 140 dB at 2 MHz is beyond 1-bit, order <= 2 at OSR <= 512
    req = translate(SystemSpec(signal_bandwidth_hz=2e6, dynamic_range_db=140))
    assert req.architecture == "out_of_scope"
    assert any("multi-bit" in w for w in req.warnings)


def test_power_infeasible_flagged_with_ratio():
    req = translate(SystemSpec(signal_bandwidth_hz=20e6, dynamic_range_db=74, power_budget_w=10e-6))
    assert req.power_feasible is False
    assert any("infeasible" in w for w in req.warnings)


def test_jitter_that_eats_the_budget_is_flagged():
    req = translate(SystemSpec(signal_bandwidth_hz=40e6, dynamic_range_db=68, clock_jitter_s=2e-12))
    assert req.jitter_snr_db == pytest.approx(66.0, abs=0.1)
    assert any("whole noise budget" in w for w in req.warnings)
    assert req.jitter_max_s < 2e-12
    # Regression: it used to report a ~10 GF minimum cap here, derived from a negative budget.
    assert req.c_min_f is None and req.comp_noise_max_v is None
    assert req.tau_max_s is not None


def test_enob_input_is_converted_to_dr():
    req = translate(SystemSpec(signal_bandwidth_hz=500e3, enob=12))
    assert req.required_dr_db == pytest.approx(74.0 + 3.0, abs=0.01)


def test_sar_cap_is_max_of_noise_and_matching_limits():
    req = translate(SystemSpec(signal_bandwidth_hz=100e3, dynamic_range_db=84, latency_max_s=2e-6))
    matching = next(s.value for s in req.derivation if s.quantity == "C_total min (matching)")
    noise = next(s.value for s in req.derivation if s.quantity == "C_total min (noise)")
    assert req.c_min_f == max(matching, noise)
