"""Behavioural discrete-time delta-sigma modulator: order 1 or 2, 1-bit quantiser.

Knobs: loop order, OSR (sets fs), sampling cap C_s (kT/C noise, OTA load -> power), OTA DC
gain (integrator leakage -> noise leaks into band; more gain costs power and area).
Second order uses the Boser-Wooley structure (integrator gains 0.5, 0.5).
Not modelled: OTA slewing, integrator clipping, capacitor mismatch, decimation filter design.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from adcagent.formulas import K_BOLTZMANN
from adcagent.sim.metrics import coherent_bin, sndr_sfdr
from adcagent.tech import TECH, Tech

INPUT_DBFS = -6.0  # 1-bit loops overload near full scale; measure at -6 dBFS and add it back for DR


@dataclass(frozen=True)
class DsmDesign:
    order: int
    osr: int
    c_s_ff: float
    ota_gain_db: float

    @classmethod
    def from_dict(cls, d: dict) -> DsmDesign:
        return cls(int(d["order"]), int(d["osr"]), float(d["c_s_ff"]), float(d["ota_gain_db"]))


def dsm_power_area(design: DsmDesign, bw: float, v_fs: float, tech: Tech = TECH) -> tuple[float, float, dict]:
    fs = 2 * bw * design.osr
    c_s = design.c_s_ff * 1e-15
    gm = 2 * math.pi * tech.ota_settle_ratio * fs * tech.ota_load_factor * c_s
    gain_cost = 1.0 + max(0.0, design.ota_gain_db - 40.0) / 40.0  # cascoding / gain boosting
    power = {
        "ota": design.order * tech.vdd * gm / tech.ota_gm_over_id * gain_cost,
        "input_drive": fs * 0.5 * c_s * v_fs * tech.vdd,
        "comparator": fs * tech.dsm_comp_energy_j,
        "decimator": fs * tech.decimator_energy_j_per_sample * design.order,
    }
    area = (
        design.order * 3 * design.c_s_ff / tech.cap_density_ff_per_um2  # C_s + 2 C_s integrating cap
        + design.order * tech.ota_area_um2 * gain_cost
        + tech.decimator_area_um2
    )
    return sum(power.values()), area, power


def _one_record(design: DsmDesign, bw: float, v_fs: float, jitter_s: float, seed: int, n_samples: int,
                tech: Tech) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    fs = 2 * bw * design.osr
    band = n_samples // (2 * design.osr)
    j = coherent_bin(bw / 3, fs, n_samples, max_bin=band - 4)
    if j < 5:
        raise ValueError("record too short for this OSR")
    f_sig = j * fs / n_samples
    t = np.arange(n_samples) / fs
    if jitter_s > 0:
        t = t + rng.normal(0.0, jitter_s, n_samples)
    amp = 10 ** (INPUT_DBFS / 20)  # normalised: +-1 == +-v_fs/2
    u = amp * np.sin(2 * np.pi * f_sig * t)
    noise_rms = math.sqrt(2 * K_BOLTZMANN * tech.temp_k / (design.c_s_ff * 1e-15)) / (v_fs / 2)
    u = (u + rng.normal(0.0, noise_rms, n_samples)).tolist()
    p = 1.0 - 1.0 / 10 ** (design.ota_gain_db / 20)

    y = np.empty(n_samples)
    x1 = x2 = 0.0
    if design.order == 1:
        for k, uk in enumerate(u):
            v = 1.0 if x1 >= 0 else -1.0
            y[k] = v
            x1 = p * x1 + uk - v
    elif design.order == 2:
        for k, uk in enumerate(u):
            v = 1.0 if x2 >= 0 else -1.0
            y[k] = v
            x2 = p * x2 + 0.5 * (x1 - v)
            x1 = p * x1 + 0.5 * (uk - v)
    else:
        raise ValueError("order must be 1 or 2")
    return sndr_sfdr(y, j, band_bins=band, window="hann", exclude_dc_bins=4)


def simulate_dsm(design: DsmDesign, bw: float, v_fs: float = 1.0, jitter_s: float = 0.0,
                 seeds: tuple[int, ...] = (0,), n_samples: int = 2**15, tech: Tech = TECH) -> dict:
    if design.osr < 8 or design.c_s_ff <= 0:
        raise ValueError("osr must be >= 8 and c_s_ff positive")
    runs = [_one_record(design, bw, v_fs, jitter_s, s, n_samples, tech) for s in seeds]
    sndr = min(r[0] for r in runs)
    power, area, breakdown = dsm_power_area(design, bw, v_fs, tech)
    dr = sndr - INPUT_DBFS
    return {
        "architecture": "dsm",
        "design": asdict(design),
        "fs_hz": 2 * bw * design.osr,
        "dr_db": dr,
        "enob": (dr - 1.76) / 6.02,
        "sfdr_db": min(r[1] for r in runs),
        "power_w": power,
        "area_um2": area,
        "power_breakdown_w": breakdown,
        "seeds": list(seeds),
    }
