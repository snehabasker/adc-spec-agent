"""The behavioural models must reproduce the textbook relations they are meant to illustrate."""

import pytest

from adcagent import formulas as f
from adcagent.sim.dsm import DsmDesign, simulate_dsm
from adcagent.sim.metrics import coherent_bin
from adcagent.sim.sar import SarDesign, sar_power_area, simulate_sar
from adcagent.spec import DSM_PRACTICAL_LOSS_DB

IDEAL_KNOBS = {"c_unit_ff": 200.0, "switch_w_um": 1000.0, "comp_noise_uv": 1.0}


@pytest.mark.parametrize("n", [8, 10, 12])
def test_near_ideal_sar_hits_602n_plus_176(n):
    r = simulate_sar(SarDesign(n, **IDEAL_KNOBS), fs=1e6, f_in=0.4e6)
    assert r["dr_db"] == pytest.approx(f.sndr_from_enob(n), abs=0.5)


def test_smaller_caps_cost_dynamic_range():
    drs = [simulate_sar(SarDesign(10, cu, 1000.0, 1.0), fs=1e6, f_in=0.4e6)["dr_db"] for cu in (0.8, 0.2, 0.05)]
    assert drs[0] > drs[1] > drs[2]


def test_jitter_limit_matches_formula():
    # settled design (tau << t_track), so jitter is the only big non-ideality
    r = simulate_sar(SarDesign(12, 10.0, 2000.0, 1.0), fs=100e6, f_in=40e6, jitter_s=2e-12)
    expected = f.combine_snr_db(f.sndr_from_enob(12), f.jitter_snr_db(40e6, 2e-12))
    assert r["dr_db"] == pytest.approx(expected, abs=1.5)


def test_incomplete_settling_collapses_dr():
    fast = simulate_sar(SarDesign(10, 2.0, 100.0, 1.0), fs=50e6, f_in=20e6)
    slow = simulate_sar(SarDesign(10, 2.0, 1.0, 1.0), fs=50e6, f_in=20e6)
    assert fast["tau_s"] < f.max_time_constant(0.25 / 50e6, 10) < slow["tau_s"]
    assert fast["dr_db"] - slow["dr_db"] > 20


def test_comparator_noise_cost_power():
    quiet, _, _ = sar_power_area(SarDesign(10, 1.0, 10.0, 50.0), 1e6, 1.0)
    noisy, _, _ = sar_power_area(SarDesign(10, 1.0, 10.0, 500.0), 1e6, 1.0)
    assert quiet > noisy


def test_sar_is_deterministic_per_seed():
    d = SarDesign(10, 0.3, 50.0, 100.0)
    assert simulate_sar(d, fs=1e6)["dr_db"] == simulate_sar(d, fs=1e6)["dr_db"]


@pytest.mark.parametrize("bad", [SarDesign(3, 1, 1, 1), SarDesign(10, 0, 1, 1), SarDesign(10, 1, -1, 1)])
def test_invalid_sar_design_rejected(bad):
    with pytest.raises(ValueError):
        simulate_sar(bad, fs=1e6)


def _dsm(order, osr, gain=100.0, cs=1e5):
    return simulate_dsm(DsmDesign(order, osr, cs, gain), bw=20e3)["dr_db"]


def test_dsm_noise_shaping_slope():
    # ideal: +9 dB (L=1) and +15 dB (L=2) per OSR doubling
    assert 5 < _dsm(1, 128) - _dsm(1, 64) < 13
    assert 12 < _dsm(2, 128) - _dsm(2, 64) < 18


def test_dsm_matches_ideal_formula_minus_practical_loss():
    for osr in (64, 128, 256):
        loss = f.dsm_ideal_sqnr_db(2, osr) - _dsm(2, osr)
        assert loss == pytest.approx(DSM_PRACTICAL_LOSS_DB, abs=2.5)


def test_dsm_low_ota_gain_leaks_noise():
    assert _dsm(2, 256, gain=80.0) - _dsm(2, 256, gain=30.0) > 10


def test_dsm_small_cap_is_thermal_limited():
    assert _dsm(2, 256, cs=1e5) - _dsm(2, 256, cs=20.0) > 10


def test_dsm_rejects_bad_order_and_osr():
    with pytest.raises(ValueError):
        simulate_dsm(DsmDesign(3, 64, 1000.0, 60.0), bw=20e3)
    with pytest.raises(ValueError):
        simulate_dsm(DsmDesign(2, 4, 1000.0, 60.0), bw=20e3)


def test_coherent_bin_is_odd_and_in_range():
    j = coherent_bin(0.4e6, 1e6, 4096)
    assert j % 2 == 1 and j <= 0.4 * 4096
