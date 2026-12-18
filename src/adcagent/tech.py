"""Illustrative technology and modelling constants.

These are NOT from a real PDK. They are round numbers of the right order of magnitude
for a ~1 V CMOS node, chosen so the trade-offs have the right *shape*: noise wants big
capacitors, speed wants small ones, linearity wants big devices, power wants all of
them small. Every number a design decision depends on lives here so it can be read,
questioned and changed in one place.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Tech:
    vdd: float = 1.0  # V supply, also the DAC reference
    temp_k: float = 300.0
    # Sampling switch: R_on = ron_ohm_um / W, with a signal-dependent part (non-bootstrapped switch).
    ron_ohm_um: float = 2000.0
    ron_signal_coeff: float = 0.3  # fractional R_on change per volt of input
    switch_gate_ff_per_um: float = 1.0  # gate cap driven every sample
    switch_area_um2_per_um: float = 2.0
    # Capacitors (MOM-like)
    cap_density_ff_per_um2: float = 2.0
    a_c: float = 0.005  # unit-cap mismatch: sigma(dC/C) = a_c / sqrt(C/fF)
    # Dynamic comparator: input-referred noise sigma^2 = noise_factor * kT / C_eff,
    # energy per decision = C_eff * vdd^2, area from C_eff at gate-cap density.
    comp_noise_factor: float = 4.0
    gate_cap_density_ff_per_um2: float = 10.0
    comp_fixed_area_um2: float = 50.0
    # SAR logic, per bit cycle
    logic_energy_j: float = 20e-15
    logic_area_um2_per_bit: float = 60.0
    # SAR conversion timing: fraction of the period spent tracking the input
    track_fraction: float = 0.25
    # DAC switching energy factor (E = k C_total Vref^2; ~0.5 for Vcm-based switching)
    dac_energy_factor: float = 0.5
    # Delta-sigma loop filter OTA: GBW = settle_ratio * fs, gm/Id fixed
    ota_settle_ratio: float = 5.0
    ota_gm_over_id: float = 15.0
    ota_load_factor: float = 1.5  # load = factor * C_s
    ota_area_um2: float = 2000.0
    dsm_comp_energy_j: float = 50e-15
    decimator_energy_j_per_sample: float = 0.3e-12
    decimator_area_um2: float = 20000.0


TECH = Tech()

# Literature anchors used for the quick feasibility check (not for the simulator).
# Practical, not record, figures of merit (Murmann ADC survey order of magnitude).
PRACTICAL_WALDEN_FOM_SAR = 5e-15  # J / conversion-step
PRACTICAL_SCHREIER_FOM_DSM = 175.0  # dB

# Architecture regions (rule-of-thumb, single-channel, no calibration).
SAR_MAX_FS_HZ = 200e6
SAR_MAX_ENOB = 15.0
SAR_CALIBRATION_WARN_ENOB = 12.0
DSM_MAX_BW_HZ = 2e6
DSM_MIN_ENOB = 14.0
DSM_LATENCY_OUTPUT_SAMPLES = 10  # decimation-filter group delay, in output samples

NYQUIST_GUARD = 1.25  # fs = 2 * BW * guard, room for the anti-alias filter roll-off
