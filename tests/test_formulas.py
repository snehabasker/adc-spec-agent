import math

import pytest

from adcagent import formulas as f


def test_ideal_sndr_and_inverse():
    assert f.sndr_from_enob(12) == pytest.approx(74.0, abs=0.01)
    assert f.enob_from_sndr(f.sndr_from_enob(9.3)) == pytest.approx(9.3)


def test_quantisation_noise_gives_textbook_sqnr():
    for n in (8, 12, 16):
        sqnr = f.snr_db(f.full_scale_sine_power(1.0), f.quantization_noise_power(n, 1.0))
        assert sqnr == pytest.approx(6.02 * n + 1.76, abs=0.05)


def test_ktc_cap_for_12_bits_is_about_0p8_pF():
    # kT/C equal to quantisation noise at 12 bits, 1 V full scale: C = 12 kT 2^24 / V^2
    c = f.min_sampling_cap(f.sndr_from_enob(12), 1.0)
    assert c == pytest.approx(12 * f.K_BOLTZMANN * 300 * 2**24, rel=0.01)
    assert 0.7e-12 < c < 0.9e-12


def test_oversampling_shrinks_the_cap():
    assert f.min_sampling_cap(90, 1.0, osr=64) == pytest.approx(f.min_sampling_cap(90, 1.0) / 64)


def test_jitter_example_and_inverse():
    assert f.jitter_snr_db(100e6, 1e-12) == pytest.approx(64.0, abs=0.1)
    assert f.max_jitter(f.jitter_snr_db(40e6, 2e-12), 40e6) == pytest.approx(2e-12)


def test_settling_constants():
    assert f.settling_time_constants(10) == pytest.approx(11 * math.log(2))
    assert f.max_time_constant(1e-9, 10) == pytest.approx(1e-9 / (11 * math.log(2)))


def test_opamp_gain_and_foms():
    assert f.opamp_min_gain(10, 0.5) == 4096
    assert f.walden_fom(1e-3, 10, 1e6) == pytest.approx(1e-3 / (1024 * 1e6))
    assert f.schreier_fom(100, 20e3, 1e-3) == pytest.approx(100 + 10 * math.log10(20e6))


def test_dsm_ideal_sqnr_slope_per_octave():
    # each doubling of OSR adds (2L+1) * 3.01 dB
    for order in (1, 2):
        step = f.dsm_ideal_sqnr_db(order, 128) - f.dsm_ideal_sqnr_db(order, 64)
        assert step == pytest.approx((2 * order + 1) * 3.0103, abs=0.01)
    assert f.dsm_ideal_sqnr_db(2, 256) == pytest.approx(115.3, abs=0.1)


def test_combine_snr():
    assert f.combine_snr_db(60, 60) == pytest.approx(60 - 3.0103, abs=1e-3)
    assert f.combine_snr_db(60, 200) == pytest.approx(60, abs=1e-6)


def test_unit_cap_for_dnl_grows_2x_per_bit():
    assert f.min_unit_cap_for_dnl(11, 0.005) / f.min_unit_cap_for_dnl(10, 0.005) == pytest.approx(2.0)


def test_calculator_registry_entries_are_callable():
    for name, (fn, params) in f.CALCULATORS.items():
        assert callable(fn) and params, name


def test_jitter_snr_rejects_zero_jitter():
    with pytest.raises(ValueError):
        f.jitter_snr_db(1e6, 0.0)
