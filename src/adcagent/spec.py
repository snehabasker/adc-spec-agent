"""System specification -> electrical ADC requirements, with a derivation trail.

This is the deterministic "spec translation" step. Every derived quantity is recorded
with the formula that produced it and the system-level spec that drove it, so a
designer can audit why (say) the sampling capacitor must be at least 2 pF.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

from adcagent import formulas as f
from adcagent import tech as t

DEFAULT_MARGIN_DB = 3.0
# Real 1-bit delta-sigma loops lose SQNR against the ideal formula (overload, input
# backed off to -6 dBFS for stability). Calibrated against sim/dsm.py by
# tests/test_sim.py::test_dsm_matches_ideal_formula_minus_practical_loss.
DSM_PRACTICAL_LOSS_DB = 10.0
DSM_OSR_CHOICES = (16, 32, 64, 128, 256, 512)
DSM_ORDERS = (1, 2)


class SpecError(ValueError):
    """The system spec is incomplete or contradictory."""


@dataclass
class SystemSpec:
    signal_bandwidth_hz: float | None = None
    dynamic_range_db: float | None = None
    enob: float | None = None  # alternative to dynamic_range_db
    power_budget_w: float | None = None
    latency_max_s: float | None = None
    clock_jitter_s: float | None = None
    v_fs: float = 1.0
    margin_db: float = DEFAULT_MARGIN_DB
    application: str = ""

    @classmethod
    def from_dict(cls, d: dict) -> SystemSpec:
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__ and v is not None}
        return cls(**known)


@dataclass
class Step:
    quantity: str
    value: float | str
    unit: str
    formula: str
    driven_by: str


@dataclass
class AdcRequirements:
    architecture: str  # "sar" | "dsm" | "out_of_scope"
    required_dr_db: float
    required_enob: float
    signal_bandwidth_hz: float
    v_fs: float
    fs_hz: float | None = None
    n_bits: int | None = None  # SAR quantiser resolution
    order: int | None = None  # delta-sigma loop order
    osr: int | None = None
    c_min_f: float | None = None
    comp_noise_max_v: float | None = None
    tau_max_s: float | None = None
    opamp_gain_min_db: float | None = None
    jitter_snr_db: float | None = None
    jitter_max_s: float | None = None
    power_budget_w: float | None = None
    power_floor_w: float | None = None
    power_feasible: bool | None = None
    latency_s: float | None = None
    clock_jitter_s: float | None = None
    warnings: list[str] = field(default_factory=list)
    derivation: list[Step] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def note(self, quantity, value, unit, formula, driven_by) -> None:
        self.derivation.append(Step(quantity, value, unit, formula, driven_by))


def _validate(spec: SystemSpec) -> None:
    missing = []
    if not spec.signal_bandwidth_hz or spec.signal_bandwidth_hz <= 0:
        missing.append("signal_bandwidth_hz")
    if spec.dynamic_range_db is None and spec.enob is None:
        missing.append("dynamic_range_db (or enob)")
    if missing:
        raise SpecError("missing or invalid: " + ", ".join(missing))
    if spec.v_fs <= 0:
        raise SpecError("v_fs must be positive")
    if spec.power_budget_w is not None and spec.power_budget_w <= 0:
        raise SpecError("power_budget_w must be positive")


def translate(spec: SystemSpec) -> AdcRequirements:
    """Translate a system spec into ADC requirements. Raises SpecError if it is incomplete."""
    _validate(spec)
    bw = float(spec.signal_bandwidth_hz)
    if spec.dynamic_range_db is not None:
        dr = float(spec.dynamic_range_db)
        dr_src = f"dynamic range {dr:g} dB"
    else:
        dr = f.sndr_from_enob(float(spec.enob))
        dr_src = f"ENOB {spec.enob:g}"
    dr_req = dr + spec.margin_db
    enob = f.enob_from_sndr(dr_req)

    req = AdcRequirements(
        architecture="",
        required_dr_db=dr_req,
        required_enob=enob,
        signal_bandwidth_hz=bw,
        v_fs=spec.v_fs,
        power_budget_w=spec.power_budget_w,
        clock_jitter_s=spec.clock_jitter_s,
    )
    if spec.enob is not None and spec.dynamic_range_db is None:
        req.note("system DR", round(dr, 2), "dB", "6.02*ENOB + 1.76", dr_src)
    req.note("required DR", round(dr_req, 2), "dB", f"DR + {spec.margin_db:g} dB design margin", dr_src)
    req.note("required ENOB", round(enob, 2), "bit", "(DR_req - 1.76)/6.02", "required DR")

    fs_nyq = 2 * bw * t.NYQUIST_GUARD
    dsm_latency = t.DSM_LATENCY_OUTPUT_SAMPLES / fs_nyq
    latency_ok_dsm = spec.latency_max_s is None or dsm_latency <= spec.latency_max_s

    if fs_nyq > t.SAR_MAX_FS_HZ:
        req.architecture = "out_of_scope"
        req.fs_hz = fs_nyq
        req.warnings.append(
            f"Nyquist rate {fs_nyq / 1e6:.0f} MS/s exceeds the single-channel SAR region "
            f"({t.SAR_MAX_FS_HZ / 1e6:.0f} MS/s): needs pipeline or time-interleaved SAR, "
            "which this toolkit does not model."
        )
    elif bw <= t.DSM_MAX_BW_HZ and enob >= t.DSM_MIN_ENOB and latency_ok_dsm:
        req.architecture = "dsm"
    elif enob <= t.SAR_MAX_ENOB:
        req.architecture = "sar"
        if not latency_ok_dsm and bw <= t.DSM_MAX_BW_HZ and enob >= t.DSM_MIN_ENOB:
            req.warnings.append(
                f"Delta-sigma excluded: decimation latency ~{dsm_latency * 1e6:.1f} us exceeds "
                f"the {spec.latency_max_s * 1e6:.1f} us limit."
            )
    else:
        req.architecture = "out_of_scope"
        req.warnings.append(
            f"ENOB {enob:.1f} is above the uncalibrated SAR region and delta-sigma is excluded "
            "(bandwidth or latency); needs a calibrated or hybrid architecture."
        )
    req.note("architecture", req.architecture, "", "rule-of-thumb regions (tech.py)",
             f"BW {bw:g} Hz, ENOB {enob:.1f}, latency {spec.latency_max_s}")

    if req.architecture == "sar":
        _sar_budget(req, spec, fs_nyq)
    elif req.architecture == "dsm":
        _dsm_budget(req, spec, fs_nyq)

    if req.architecture != "out_of_scope":
        _power_check(req)
    return req


def _sar_budget(req: AdcRequirements, spec: SystemSpec, fs: float) -> None:
    tech = t.TECH
    bw, v_fs = req.signal_bandwidth_hz, req.v_fs
    req.note("fs (Nyquist)", fs, "Hz", f"2 * BW * {t.NYQUIST_GUARD} (anti-alias guard)", "signal bandwidth")
    if spec.latency_max_s is not None and 1 / fs > spec.latency_max_s:
        # One SAR conversion takes a full sample period, so the latency limit sets a minimum fs.
        fs = 1 / spec.latency_max_s
        req.note("fs (latency)", fs, "Hz", "1 / latency_max (one conversion per period)", "latency limit")
        req.warnings.append(
            f"Latency limit {spec.latency_max_s * 1e6:g} us forces fs up to {fs / 1e3:g} kS/s "
            f"({fs / (2 * bw):.1f}x the signal bandwidth x2), which costs power."
        )
    req.fs_hz = fs
    req.latency_s = 1 / fs
    n = math.ceil(req.required_enob) + 1
    req.n_bits = n
    req.note("N (quantiser bits)", n, "bit", "ceil(ENOB_req) + 1, leaves room for thermal noise", "required ENOB")
    if req.required_enob > t.SAR_CALIBRATION_WARN_ENOB:
        req.warnings.append(
            f"ENOB {req.required_enob:.1f} > {t.SAR_CALIBRATION_WARN_ENOB:g}: uncalibrated cap matching "
            "forces very large capacitors; a real design would calibrate."
        )

    p_sig = f.full_scale_sine_power(v_fs)
    p_tot = f.noise_power_for_snr(req.required_dr_db, v_fs)
    p_q = f.quantization_noise_power(n, v_fs)
    p_rest = p_tot - p_q
    p_j = 0.0
    if spec.clock_jitter_s:
        req.jitter_snr_db = f.jitter_snr_db(bw, spec.clock_jitter_s)
        p_j = p_sig / 10 ** (req.jitter_snr_db / 10)
        req.note("jitter-limited SNR", round(req.jitter_snr_db, 2), "dB", "-20 log10(2 pi f_in sigma_j)",
                 f"clock jitter {spec.clock_jitter_s:g} s at f_in = BW")
        if p_j >= p_rest:
            req.warnings.append(
                f"Clock jitter alone (SNR {req.jitter_snr_db:.1f} dB) uses the whole noise budget: "
                "a cleaner clock is required, no sizing fixes this."
            )
        elif p_j > 0.5 * p_rest:
            req.warnings.append(
                f"Clock jitter takes {100 * p_j / p_rest:.0f}% of the non-quantisation noise budget."
            )
    req.jitter_max_s = f.max_jitter(f.snr_db(p_sig, max(p_rest, 1e-30) * 0.5), bw)
    req.note("max clock jitter", req.jitter_max_s, "s", "jitter may use <= 50% of non-quantisation noise",
             "required DR, bandwidth")
    t_track = tech.track_fraction / fs
    req.tau_max_s = f.max_time_constant(t_track, n)
    req.note("sampling tau max", req.tau_max_s, "s", "t_track / ((N+1) ln 2)", "fs, N bits")
    if p_j >= p_rest:
        # Nothing is left for kT/C or the comparator: any target derived from it would be absurd.
        req.note("C_total min, comparator noise max", "none", "", "no noise budget left after jitter",
                 "clock jitter")
        return
    # Budget after quantisation and jitter: 40% kT/C, 40% comparator, 20% distortion (mismatch, settling)
    p_free = p_rest - p_j
    p_ktc = 0.4 * p_free
    p_comp = 0.4 * p_free
    c_noise = f.K_BOLTZMANN * tech.temp_k / p_ktc
    c_dnl = 2**n * f.min_unit_cap_for_dnl(n, tech.a_c) * 1e-15
    req.c_min_f = max(c_noise, c_dnl)
    req.note("C_total min (noise)", c_noise, "F", "kT / (40% of remaining noise budget)", "required DR")
    req.note("C_total min (matching)", c_dnl, "F", "2^N * C_u, C_u from 3-sigma MSB DNL < 0.5 LSB",
             "N bits, cap mismatch a_c")
    req.comp_noise_max_v = math.sqrt(p_comp)
    req.note("comparator noise max", req.comp_noise_max_v, "V rms", "sqrt(40% of remaining noise budget)",
             "required DR")


def _dsm_budget(req: AdcRequirements, spec: SystemSpec, fs_nyq: float) -> None:
    tech = t.TECH
    bw, v_fs = req.signal_bandwidth_hz, req.v_fs
    target_sqnr = req.required_dr_db + 6.0  # keep quantisation noise <= 1/4 of the budget
    best = None
    for order in DSM_ORDERS:
        for osr in DSM_OSR_CHOICES:
            sqnr = f.dsm_ideal_sqnr_db(order, osr) - DSM_PRACTICAL_LOSS_DB
            if sqnr >= target_sqnr and (best is None or osr < best[1] or (osr == best[1] and order < best[0])):
                best = (order, osr, sqnr)
            if sqnr >= target_sqnr:
                break
    if best is None:
        req.architecture = "out_of_scope"
        req.warnings.append(
            f"No 1-bit order<=2 modulator with OSR<={DSM_OSR_CHOICES[-1]} reaches {target_sqnr:.0f} dB SQNR; "
            "needs higher order or a multi-bit quantiser (not modelled)."
        )
        return
    order, osr, sqnr = best
    req.order, req.osr = order, osr
    req.fs_hz = 2 * bw * osr
    req.latency_s = t.DSM_LATENCY_OUTPUT_SAMPLES / fs_nyq
    req.note("loop order, OSR", f"L={order}, OSR={osr}", "",
             f"smallest OSR with ideal SQNR - {DSM_PRACTICAL_LOSS_DB:g} dB >= DR_req + 6 dB",
             "required DR")
    req.note("fs", req.fs_hz, "Hz", "2 * BW * OSR", "signal bandwidth, OSR")
    p_tot = f.noise_power_for_snr(req.required_dr_db, v_fs)
    p_q = f.noise_power_for_snr(sqnr, v_fs)
    p_ktc = 0.8 * (p_tot - p_q)
    # Two sampling phases per cycle -> 2kT/C, of which 1/OSR falls in band.
    req.c_min_f = 2 * f.K_BOLTZMANN * tech.temp_k / (p_ktc * osr)
    req.note("C_s min", req.c_min_f, "F", "2kT / (OSR * 80% of non-quantisation noise)", "required DR, OSR")
    req.opamp_gain_min_db = 20 * math.log10(osr)
    req.note("OTA DC gain min", round(req.opamp_gain_min_db, 1), "dB", "A >= OSR (integrator leakage)", "OSR")
    if spec.clock_jitter_s:
        req.jitter_snr_db = f.jitter_snr_db(bw, spec.clock_jitter_s) + 10 * math.log10(osr)
        req.note("jitter-limited SNR", round(req.jitter_snr_db, 2), "dB",
                 "-20 log10(2 pi f_in sigma_j) + 10 log10(OSR)", "clock jitter")
        if req.jitter_snr_db < req.required_dr_db:
            req.warnings.append("Clock jitter limits SNR below the requirement.")
    if spec.latency_max_s is not None and req.latency_s > spec.latency_max_s:  # pragma: no cover - guarded
        req.warnings.append("Latency exceeds limit.")


def _power_check(req: AdcRequirements) -> None:
    if req.architecture == "sar":
        req.power_floor_w = t.PRACTICAL_WALDEN_FOM_SAR * 2**req.required_enob * req.fs_hz
        formula = f"Walden FoM {t.PRACTICAL_WALDEN_FOM_SAR:g} J/step * 2^ENOB * fs"
    else:
        req.power_floor_w = req.signal_bandwidth_hz * 10 ** (
            (req.required_dr_db - t.PRACTICAL_SCHREIER_FOM_DSM) / 10
        )
        formula = f"BW * 10^((DR - {t.PRACTICAL_SCHREIER_FOM_DSM:g} dB)/10) (Schreier FoM)"
    req.note("power floor (literature)", req.power_floor_w, "W", formula, "required DR, fs")
    if req.power_budget_w is not None:
        req.power_feasible = req.power_floor_w <= req.power_budget_w
        if not req.power_feasible:
            req.warnings.append(
                f"Power budget {req.power_budget_w:g} W is below the practical-FoM floor "
                f"{req.power_floor_w:.3g} W ({req.power_floor_w / req.power_budget_w:.0f}x): infeasible "
                "with current state of the art."
            )
