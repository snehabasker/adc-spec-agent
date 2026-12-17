"""Behavioural SAR ADC: one sine record through track-and-hold, binary-weighted cap DAC and comparator.

Non-idealities modelled (each one maps to a circuit-level knob):

=====================================  ==================================
effect                                 knob
=====================================  ==================================
kT/C sampling noise                    unit cap -> total cap
unit-cap mismatch (DNL/INL, spurs)     unit cap area (Pelgrom)
incomplete, signal-dependent settling  switch width (R_on) vs total cap
comparator noise                       comparator noise (its cap/energy)
clock jitter                           clock (given by the system spec)
quantisation                           number of bits
=====================================  ==================================

Not modelled: parasitics, reference settling, offset, metastability, layout.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from adcagent.formulas import K_BOLTZMANN
from adcagent.sim.metrics import coherent_bin, sndr_sfdr
from adcagent.tech import TECH, Tech

BACKOFF_DB = 0.5  # input amplitude below full scale


@dataclass(frozen=True)
class SarDesign:
    n_bits: int
    c_unit_ff: float
    switch_w_um: float
    comp_noise_uv: float

    @classmethod
    def from_dict(cls, d: dict) -> SarDesign:
        return cls(int(d["n_bits"]), float(d["c_unit_ff"]), float(d["switch_w_um"]), float(d["comp_noise_uv"]))


def sar_power_area(design: SarDesign, fs: float, v_fs: float, tech: Tech = TECH) -> tuple[float, float, dict]:
    n = design.n_bits
    c_tot = 2**n * design.c_unit_ff * 1e-15
    sigma_c = design.comp_noise_uv * 1e-6
    c_comp = tech.comp_noise_factor * K_BOLTZMANN * tech.temp_k / sigma_c**2
    energy = {
        "dac": tech.dac_energy_factor * c_tot * tech.vdd**2,
        "input_drive": 0.5 * c_tot * v_fs * tech.vdd,
        "comparator": n * c_comp * tech.vdd**2,
        "logic": n * tech.logic_energy_j,
        "switch_drive": 2 * tech.switch_gate_ff_per_um * 1e-15 * design.switch_w_um * tech.vdd**2,
    }
    power = {k: v * fs for k, v in energy.items()}
    area = (
        2**n * design.c_unit_ff / tech.cap_density_ff_per_um2
        + design.switch_w_um * tech.switch_area_um2_per_um
        + c_comp * 1e15 / tech.gate_cap_density_ff_per_um2 + tech.comp_fixed_area_um2
        + n * tech.logic_area_um2_per_bit
    )
    return sum(power.values()), area, power


def _one_record(design: SarDesign, fs: float, v_fs: float, f_in: float, jitter_s: float, seed: int,
                n_samples: int, tech: Tech) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = design.n_bits
    c_tot = 2**n * design.c_unit_ff * 1e-15
    amp = 0.5 * v_fs * 10 ** (-BACKOFF_DB / 20)
    j = coherent_bin(f_in, fs, n_samples)
    f_sig = j * fs / n_samples
    t = np.arange(n_samples) / fs
    if jitter_s > 0:
        t = t + rng.normal(0.0, jitter_s, n_samples)
    v_in = amp * np.sin(2 * np.pi * f_sig * t)

    # Track-and-hold: first-order settling with an input-dependent R_on (non-bootstrapped switch).
    t_track = tech.track_fraction / fs
    r_on = tech.ron_ohm_um / design.switch_w_um * (1.0 + tech.ron_signal_coeff * v_in)
    alpha = np.exp(-t_track / (r_on * c_tot))
    v_s = np.empty(n_samples)
    prev = 0.0
    for k, (a, v) in enumerate(zip(alpha.tolist(), v_in.tolist(), strict=True)):
        prev = a * prev + (1.0 - a) * v
        v_s[k] = prev
    v_s += rng.normal(0.0, math.sqrt(K_BOLTZMANN * tech.temp_k / c_tot), n_samples)

    # Binary-weighted DAC from 2^N mismatched unit caps (MSB first, plus one dummy unit).
    sigma_u = tech.a_c / math.sqrt(design.c_unit_ff)
    units = 1.0 + rng.normal(0.0, sigma_u, 2**n)
    sizes = [2 ** (n - 1 - i) for i in range(n)]
    edges = np.cumsum([0, *sizes])
    weights = np.array([units[edges[i]:edges[i + 1]].sum() for i in range(n)])
    w_total = units.sum()

    sigma_comp = design.comp_noise_uv * 1e-6
    acc = np.zeros(n_samples)
    code = np.zeros(n_samples)
    for i in range(n):
        threshold = -v_fs / 2 + v_fs * (acc + weights[i]) / w_total
        bit = (v_s + rng.normal(0.0, sigma_comp, n_samples)) > threshold
        acc += bit * weights[i]
        code += bit * sizes[i]
    out = (code + 0.5) * v_fs / 2**n - v_fs / 2
    return sndr_sfdr(out, j)


def simulate_sar(design: SarDesign, fs: float, v_fs: float = 1.0, f_in: float | None = None,
                 jitter_s: float = 0.0, seeds: tuple[int, ...] = (0, 1, 2), n_samples: int = 4096,
                 tech: Tech = TECH) -> dict:
    """Simulate over several mismatch/noise seeds ("dies"); dynamic range is the worst die."""
    if not 4 <= design.n_bits <= 18:
        raise ValueError("n_bits must be in [4, 18]")
    if min(design.c_unit_ff, design.switch_w_um, design.comp_noise_uv) <= 0:
        raise ValueError("design values must be positive")
    f_in = f_in if f_in is not None else 0.4 * fs
    runs = [_one_record(design, fs, v_fs, f_in, jitter_s, s, n_samples, tech) for s in seeds]
    sndrs = [r[0] for r in runs]
    sfdrs = [r[1] for r in runs]
    power, area, breakdown = sar_power_area(design, fs, v_fs, tech)
    dr = min(sndrs) + BACKOFF_DB
    c_tot = 2**design.n_bits * design.c_unit_ff * 1e-15
    return {
        "architecture": "sar",
        "design": asdict(design),
        "fs_hz": fs,
        "dr_db": dr,
        "dr_db_mean": float(np.mean(sndrs)) + BACKOFF_DB,
        "enob": (dr - 1.76) / 6.02,
        "sfdr_db": min(sfdrs),
        "power_w": power,
        "area_um2": area,
        "power_breakdown_w": breakdown,
        "c_total_f": c_tot,
        "tau_s": tech.ron_ohm_um / design.switch_w_um * c_tot,
        "seeds": list(seeds),
    }
