"""Textbook data-converter relations.

Every function here is a closed-form relation from the data-converter literature
(Razavi, Pelgrom, Schreier & Temes, Walden / Murmann surveys). They are the
"calculator" tools the agent uses instead of doing arithmetic in its head, and the
reference the behavioural simulators are tested against.

Conventions: ``v_fs`` is the differential peak-to-peak full scale, so a full-scale
sine has amplitude ``v_fs / 2`` and power ``v_fs**2 / 8``. Powers are in V^2.
"""

from __future__ import annotations

import math

K_BOLTZMANN = 1.380649e-23  # J/K
T_DEFAULT = 300.0  # K


def sndr_from_enob(enob: float) -> float:
    """SNDR (dB) of an ideal converter with ``enob`` bits: 6.02 N + 1.76."""
    return 6.02 * enob + 1.76


def enob_from_sndr(sndr_db: float) -> float:
    return (sndr_db - 1.76) / 6.02


def full_scale_sine_power(v_fs: float) -> float:
    return v_fs**2 / 8.0


def quantization_noise_power(n_bits: int, v_fs: float) -> float:
    """Delta^2 / 12 with Delta = v_fs / 2^N."""
    lsb = v_fs / 2**n_bits
    return lsb**2 / 12.0


def ktc_noise_power(c_farad: float, temp_k: float = T_DEFAULT) -> float:
    """Sampled thermal noise kT/C (V^2)."""
    return K_BOLTZMANN * temp_k / c_farad


def snr_db(signal_power: float, noise_power: float) -> float:
    return 10.0 * math.log10(signal_power / noise_power)


def noise_power_for_snr(snr: float, v_fs: float) -> float:
    """Noise power (V^2) that gives ``snr`` dB against a full-scale sine."""
    return full_scale_sine_power(v_fs) / 10 ** (snr / 10.0)


def min_sampling_cap(snr_thermal_db: float, v_fs: float, osr: float = 1.0, temp_k: float = T_DEFAULT) -> float:
    """Smallest sampling capacitor (F) whose kT/C noise alone still allows ``snr_thermal_db``.

    With oversampling, only 1/OSR of the (white) kT/C noise falls in band.
    """
    allowed = noise_power_for_snr(snr_thermal_db, v_fs)
    return K_BOLTZMANN * temp_k / (allowed * osr)


def jitter_snr_db(f_in_hz: float, sigma_j_s: float) -> float:
    """SNR limit from sampling-clock jitter: -20 log10(2 pi f_in sigma_j)."""
    return -20.0 * math.log10(2.0 * math.pi * f_in_hz * sigma_j_s)


def max_jitter(snr_jitter_db: float, f_in_hz: float) -> float:
    """Largest rms clock jitter (s) that keeps the jitter-limited SNR at ``snr_jitter_db``."""
    return 10 ** (-snr_jitter_db / 20.0) / (2.0 * math.pi * f_in_hz)


def settling_time_constants(n_bits: int) -> float:
    """Number of RC time constants to settle within 1/2 LSB: (N+1) ln 2."""
    return (n_bits + 1) * math.log(2.0)


def max_time_constant(t_available_s: float, n_bits: int) -> float:
    return t_available_s / settling_time_constants(n_bits)


def opamp_min_gain(n_bits: int, beta: float) -> float:
    """Open-loop gain so the static error 1/(A beta) stays below 1/2 LSB: 2^(N+1)/beta."""
    return 2 ** (n_bits + 1) / beta


def cap_mismatch_sigma(c_unit_ff: float, a_c: float) -> float:
    """Pelgrom-style relative mismatch of one unit capacitor: A_C / sqrt(C in fF)."""
    return a_c / math.sqrt(c_unit_ff)


def min_unit_cap_for_dnl(n_bits: int, a_c: float, dnl_lsb: float = 0.5, n_sigma: float = 3.0) -> float:
    """Unit cap (fF) so the binary-weighted MSB transition DNL stays below ``dnl_lsb`` at ``n_sigma``.

    The MSB transition sees the mismatch of all 2^N unit caps: sigma_DNL ~= sigma_u sqrt(2^N) LSB.
    No calibration assumed.
    """
    sigma_u_max = dnl_lsb / (n_sigma * math.sqrt(2**n_bits))
    return (a_c / sigma_u_max) ** 2


def walden_fom(power_w: float, enob: float, fs_hz: float) -> float:
    """Walden figure of merit, J per conversion step: P / (2^ENOB fs)."""
    return power_w / (2**enob * fs_hz)


def schreier_fom(sndr_db: float, bw_hz: float, power_w: float) -> float:
    """Schreier figure of merit (dB): SNDR + 10 log10(BW / P)."""
    return sndr_db + 10.0 * math.log10(bw_hz / power_w)


def dsm_ideal_sqnr_db(order: int, osr: float, quantizer_bits: int = 1) -> float:
    """Ideal peak SQNR of an order-L delta-sigma modulator with pure differentiator NTF."""
    return (
        6.02 * quantizer_bits
        + 1.76
        + 10.0 * math.log10((2 * order + 1) / math.pi ** (2 * order))
        + (2 * order + 1) * 10.0 * math.log10(osr)
    )


def combine_snr_db(*snrs_db: float) -> float:
    """Total SNR when independent noise sources add in power."""
    return -10.0 * math.log10(sum(10 ** (-s / 10.0) for s in snrs_db))


# Registry used by the agent's ``calculate`` tool: name -> (function, argument names, doc)
CALCULATORS: dict[str, tuple] = {
    "sndr_from_enob": (sndr_from_enob, ["enob"]),
    "enob_from_sndr": (enob_from_sndr, ["sndr_db"]),
    "min_sampling_cap": (min_sampling_cap, ["snr_thermal_db", "v_fs", "osr"]),
    "jitter_snr_db": (jitter_snr_db, ["f_in_hz", "sigma_j_s"]),
    "max_jitter": (max_jitter, ["snr_jitter_db", "f_in_hz"]),
    "max_time_constant": (max_time_constant, ["t_available_s", "n_bits"]),
    "opamp_min_gain": (opamp_min_gain, ["n_bits", "beta"]),
    "min_unit_cap_for_dnl": (min_unit_cap_for_dnl, ["n_bits", "a_c"]),
    "walden_fom": (walden_fom, ["power_w", "enob", "fs_hz"]),
    "schreier_fom": (schreier_fom, ["sndr_db", "bw_hz", "power_w"]),
    "dsm_ideal_sqnr_db": (dsm_ideal_sqnr_db, ["order", "osr"]),
    "combine_snr_db": (lambda snrs: combine_snr_db(*snrs), ["snrs"]),
}
