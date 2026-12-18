"""Learned surrogate: predict dynamic range from (spec, design), trained on the design history.

Only dynamic range is learned. In these behavioural models power and area are closed-form,
so they are computed exactly; in a real flow they would come from simulation as well.

``screen`` draws a large random pool of designs for a *new* spec, predicts each one's DR,
and returns the most promising (predicted feasible with a margin, lowest power, spread along
the power/area front) to be simulated first.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from adcagent.optimize import Problem, pareto_front
from adcagent.sim.dsm import DsmDesign, dsm_power_area
from adcagent.sim.sar import SarDesign, sar_power_area


def features(arch: str, bw: float, fs: float, jitter: float, design: dict) -> list[float]:
    common = [math.log10(bw), math.log10(fs), math.log10(jitter + 1e-16)]
    if arch == "sar":
        return common + [design["n_bits"], math.log10(design["c_unit_ff"]), math.log10(design["switch_w_um"]),
                         math.log10(design["comp_noise_uv"])]
    return common + [design["order"], math.log2(design["osr"]), math.log10(design["c_s_ff"]), design["ota_gain_db"]]


def _row(arch: str, sim: dict) -> list[float]:
    req, spec = sim["req"], sim["spec"]
    fs = req["fs_hz"] if arch == "sar" else 2 * req["signal_bandwidth_hz"] * sim["design"]["osr"]
    return features(arch, req["signal_bandwidth_hz"], fs, spec.get("clock_jitter_s") or 0.0, sim["design"])


@dataclass
class Surrogate:
    arch: str
    model: HistGradientBoostingRegressor
    n_train: int

    def predict(self, rows: list[list[float]]) -> np.ndarray:
        return self.model.predict(np.asarray(rows))


def fit(sims: list[dict], arch: str, seed: int = 0) -> Surrogate:
    rows = [s for s in sims if s["req"]["architecture"] == arch]
    if len(rows) < 30:
        raise ValueError(f"need at least 30 {arch} simulations, have {len(rows)}")
    x = np.asarray([_row(arch, s) for s in rows])
    y = np.asarray([s["dr_db"] for s in rows])
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=seed).fit(x, y)
    return Surrogate(arch, model, len(rows))


def leave_spec_out_error(sims: list[dict], arch: str, folds: int = 5) -> dict:
    """Mean absolute DR error (dB) on specs held out of training, grouped by spec."""
    rows = [s for s in sims if s["req"]["architecture"] == arch]
    keys = sorted({s["spec_key"] for s in rows})
    errs, errs_feasible_region = [], []
    for f in range(folds):
        held = set(keys[f::folds])
        train = [s for s in rows if s["spec_key"] not in held]
        test = [s for s in rows if s["spec_key"] in held]
        if not test or len(train) < 30:
            continue
        model = fit(train, arch)
        pred = model.predict([_row(arch, s) for s in test])
        for s, p in zip(test, pred, strict=True):
            e = abs(p - s["dr_db"])
            errs.append(e)
            if abs(s["dr_db"] - s["req"]["required_dr_db"]) < 10:  # near the constraint, where it matters
                errs_feasible_region.append(e)
    return {"arch": arch, "n": len(errs), "mae_db": float(np.mean(errs)),
            "mae_near_constraint_db": float(np.mean(errs_feasible_region)) if errs_feasible_region else None}


def _sample_pool(problem: Problem, n: int, rng: np.random.Generator) -> list[dict]:
    space = problem.ranges()
    pool = []
    for _ in range(n):
        p = {}
        for name, (lo, hi, kind) in space.items():
            if kind == "int":
                p[name] = int(rng.integers(lo, hi + 1))
            elif kind == "log":
                p[name] = float(10 ** rng.uniform(math.log10(lo), math.log10(hi)))
            else:
                p[name] = float(rng.uniform(lo, hi))
        d = problem.design_from_params(p)
        pool.append(d.__dict__.copy())
    return pool


def screen(model: Surrogate, problem: Problem, n: int, pool_size: int = 4000, margin_db: float = 1.5,
           seed: int = 0) -> list[dict]:
    """The ``n`` most promising designs for ``problem`` according to the surrogate."""
    req = problem.req
    rng = np.random.default_rng(seed)
    pool = _sample_pool(problem, pool_size, rng)
    fs_of = (lambda d: req.fs_hz) if req.architecture == "sar" else (lambda d: 2 * req.signal_bandwidth_hz * d["osr"])
    pred = model.predict([features(req.architecture, req.signal_bandwidth_hz, fs_of(d), problem.jitter_s, d)
                          for d in pool])
    ok = [(d, p) for d, p in zip(pool, pred, strict=True) if p >= req.required_dr_db + margin_db]
    if not ok:  # nothing predicted feasible: take the highest predicted DR
        order = np.argsort(-pred)[:n]
        return [pool[i] for i in order]
    pts = []
    for d, _ in ok:
        if req.architecture == "sar":
            p, a, _ = sar_power_area(SarDesign.from_dict(d), req.fs_hz, req.v_fs)
        else:
            p, a, _ = dsm_power_area(DsmDesign.from_dict(d), req.signal_bandwidth_hz, req.v_fs)
        pts.append((math.log10(p), math.log10(a)))
    front = sorted(pareto_front(pts), key=lambda i: pts[i][0])
    chosen = [ok[i][0] for i in front]
    if len(chosen) > n:
        step = (len(chosen) - 1) / (n - 1)
        chosen = [chosen[round(i * step)] for i in range(n)]
    else:  # fill with the next-lowest-power predicted-feasible designs
        rest = sorted((i for i in range(len(ok)) if i not in set(front)), key=lambda i: pts[i][0])
        chosen += [ok[i][0] for i in rest[: n - len(chosen)]]
    return chosen
