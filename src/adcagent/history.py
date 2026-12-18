"""Design history: every past simulation, kept and reused.

A SQLite file holds past specs and every design simulated for them. Two things read it:

- warm start (``transfer_designs``): for a new spec, take the best verified designs of the
  most similar past specs of the same architecture, either as they were (``raw``) or
  rescaled with first-order circuit physics to the new spec (``scaled``);
- the learned surrogate (surrogate.py), trained on all stored simulations.

The corpus of "past projects" is synthetic (``synthetic_corpus``): in a real team it would be
the archive of earlier tape-outs and simulation runs.
"""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path

import numpy as np

from adcagent.optimize import VERIFY_MARGIN_DB, Problem, optimize
from adcagent.spec import AdcRequirements, SystemSpec, translate

DEFAULT_DB = Path("data") / "history.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS specs (
    key TEXT PRIMARY KEY, name TEXT, architecture TEXT, spec_json TEXT, req_json TEXT,
    log_bw REAL, dr_req REAL
);
CREATE TABLE IF NOT EXISTS sims (
    id INTEGER PRIMARY KEY, spec_key TEXT, design_json TEXT, dr_db REAL, power_w REAL,
    area_um2 REAL, verified_dr_db REAL, source TEXT,
    UNIQUE (spec_key, design_json)
);
"""


def spec_key(req: AdcRequirements, jitter_s: float | None) -> str:
    parts = [req.architecture, f"{req.signal_bandwidth_hz:.6g}", f"{req.required_dr_db:.2f}",
             f"{req.fs_hz:.6g}", f"{req.power_budget_w or 0:.3g}", f"{jitter_s or 0:.3g}"]
    return "|".join(parts)


def _djson(design: dict) -> str:
    return json.dumps({k: (round(v, 9) if isinstance(v, float) else v) for k, v in sorted(design.items())})


class DesignDB:
    def __init__(self, path: Path | str = DEFAULT_DB):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(self.path)
        self.con.executescript(_SCHEMA)

    def close(self) -> None:
        self.con.close()

    # -- writing ---------------------------------------------------------------------------
    def add_spec(self, name: str, spec: SystemSpec, req: AdcRequirements) -> str:
        key = spec_key(req, spec.clock_jitter_s)
        self.con.execute(
            "INSERT OR REPLACE INTO specs VALUES (?,?,?,?,?,?,?)",
            (key, name, req.architecture, json.dumps(spec.__dict__), json.dumps(req.to_dict(), default=str),
             math.log10(req.signal_bandwidth_hz), req.required_dr_db),
        )
        self.con.commit()
        return key

    def add_sim(self, key: str, design: dict, metrics: dict, source: str) -> None:
        self.con.execute(
            "INSERT OR IGNORE INTO sims (spec_key, design_json, dr_db, power_w, area_um2, source) "
            "VALUES (?,?,?,?,?,?)",
            (key, _djson(design), metrics["dr_db"], metrics["power_w"], metrics["area_um2"], source),
        )

    def set_verified(self, key: str, design: dict, verified_dr_db: float) -> None:
        self.con.execute("UPDATE sims SET verified_dr_db=? WHERE spec_key=? AND design_json=?",
                         (verified_dr_db, key, _djson(design)))

    def commit(self) -> None:
        self.con.commit()

    # -- reading ---------------------------------------------------------------------------
    def specs(self, architecture: str | None = None) -> list[dict]:
        q = "SELECT key, name, architecture, spec_json, req_json, log_bw, dr_req FROM specs"
        rows = self.con.execute(q + (" WHERE architecture=?" if architecture else ""),
                                (architecture,) if architecture else ()).fetchall()
        return [{"key": r[0], "name": r[1], "architecture": r[2], "spec": json.loads(r[3]),
                 "req": json.loads(r[4]), "log_bw": r[5], "dr_req": r[6]} for r in rows]

    def sims(self, architecture: str | None = None) -> list[dict]:
        q = ("SELECT s.spec_key, s.design_json, s.dr_db, s.power_w, s.area_um2, s.verified_dr_db, "
             "p.req_json, p.spec_json FROM sims s JOIN specs p ON s.spec_key = p.key")
        rows = self.con.execute(q + (" WHERE p.architecture=?" if architecture else ""),
                                (architecture,) if architecture else ()).fetchall()
        return [{"spec_key": r[0], "design": json.loads(r[1]), "dr_db": r[2], "power_w": r[3],
                 "area_um2": r[4], "verified_dr_db": r[5], "req": json.loads(r[6]),
                 "spec": json.loads(r[7])} for r in rows]

    def best_designs(self, key: str, dr_req: float, n: int = 2) -> list[dict]:
        """Lowest-power designs of a past spec that met it on unseen dies (fallback: on its own dies)."""
        rows = self.con.execute(
            "SELECT design_json, power_w FROM sims WHERE spec_key=? AND verified_dr_db >= ? "
            "ORDER BY power_w LIMIT ?", (key, dr_req + VERIFY_MARGIN_DB, n)).fetchall()
        if not rows:
            rows = self.con.execute(
                "SELECT design_json, power_w FROM sims WHERE spec_key=? AND dr_db >= ? ORDER BY power_w LIMIT ?",
                (key, dr_req, n)).fetchall()
        return [json.loads(r[0]) for r in rows]

    def stats(self) -> dict:
        n_specs = self.con.execute("SELECT architecture, COUNT(*) FROM specs GROUP BY architecture").fetchall()
        n_sims = self.con.execute("SELECT COUNT(*) FROM sims").fetchone()[0]
        n_ver = self.con.execute("SELECT COUNT(*) FROM sims WHERE verified_dr_db IS NOT NULL").fetchone()[0]
        return {"specs": dict(n_specs), "sims": n_sims, "verified_sims": n_ver}


# -- similarity and transfer ---------------------------------------------------------------

def _features(log_bw: float, dr_req: float) -> np.ndarray:
    # One decade of bandwidth ~ one bit of accuracy (6 dB) in "distance"; crude but explicit.
    return np.array([log_bw, dr_req / 6.02])


def nearest_specs(db: DesignDB, req: AdcRequirements, k: int = 3, exclude_key: str | None = None) -> list[dict]:
    here = _features(math.log10(req.signal_bandwidth_hz), req.required_dr_db)
    cands = [s for s in db.specs(req.architecture) if s["key"] != exclude_key]
    cands.sort(key=lambda s: float(np.linalg.norm(_features(s["log_bw"], s["dr_req"]) - here)))
    return cands[:k]


def scale_design(design: dict, old: dict, new: AdcRequirements) -> dict:
    """Rescale a past design to a new requirement with first-order circuit relations.

    SAR: total cap x 10^(dDR/10) (kT/C), comparator noise x 10^(-dDR/20), quantiser bits
    shifted by the change in N, switch width so that R_on*C still settles in the new
    period: W ~ C * fs * (N+1).
    Delta-sigma: OSR doubles per ~15 dB (order 2), in-band kT/C ~ 1/(C_s*OSR) sets C_s,
    OTA gain tracks OSR.
    """
    d_dr = new.required_dr_db - old["required_dr_db"]
    if new.architecture == "sar":
        n_old, n_new = design["n_bits"], design["n_bits"] + (new.n_bits - old["n_bits"])
        n_new = max(6, min(16, n_new))
        c_old = 2**n_old * design["c_unit_ff"]
        c_new = c_old * 10 ** (d_dr / 10)
        return {
            "n_bits": n_new,
            "c_unit_ff": c_new / 2**n_new,
            "comp_noise_uv": design["comp_noise_uv"] * 10 ** (-d_dr / 20),
            "switch_w_um": design["switch_w_um"] * (c_new / c_old) * (new.fs_hz / old["fs_hz"])
            * ((n_new + 1) / (n_old + 1)),
        }
    if new.architecture == "dsm":
        steps = round(d_dr / 15.0)
        osr_new = int(min(512, max(16, design["osr"] * 2**steps)))
        ratio = osr_new / design["osr"]
        return {
            "order": design["order"],
            "osr": osr_new,
            "c_s_ff": design["c_s_ff"] * 10 ** (d_dr / 10) / ratio,
            "ota_gain_db": design["ota_gain_db"] + 20 * math.log10(ratio),
        }
    raise ValueError(f"cannot transfer to {new.architecture!r}")


def transfer_designs(db: DesignDB, req: AdcRequirements, mode: str = "scaled", k_specs: int = 3,
                     per_spec: int = 2) -> list[dict]:
    """Starting designs for a new requirement from its nearest past specs."""
    if mode not in ("raw", "scaled"):
        raise ValueError("mode must be raw or scaled")
    out = []
    for s in nearest_specs(db, req, k_specs):
        for d in db.best_designs(s["key"], s["dr_req"], per_spec):
            out.append(d if mode == "raw" else scale_design(d, s["req"], req))
    return out


# -- building the history --------------------------------------------------------------------

def synthetic_corpus(n_sar: int = 20, n_dsm: int = 10, seed: int = 7) -> list[tuple[str, SystemSpec]]:
    """Plausible past projects: SAR 10 kHz-30 MHz / 50-80 dB, delta-sigma 5-500 kHz / 88-100 dB.

    Power budgets are 3-30x the literature floor, so most are comfortably feasible.
    """
    rng = np.random.default_rng(seed)
    out: list[tuple[str, SystemSpec]] = []
    plan = [("sar", n_sar, (4.0, 7.5), (50.0, 80.0)), ("dsm", n_dsm, (3.7, 5.7), (88.0, 100.0))]
    for arch, n, (lbw_lo, lbw_hi), (dr_lo, dr_hi) in plan:
        made = 0
        while made < n:
            bw = 10 ** rng.uniform(lbw_lo, lbw_hi)
            dr = round(float(rng.uniform(dr_lo, dr_hi)), 1)
            jitter = float(rng.choice([0.0, 0.3e-12, 1e-12])) if arch == "sar" else 0.0
            spec = SystemSpec(signal_bandwidth_hz=float(f"{bw:.3g}"), dynamic_range_db=dr,
                              clock_jitter_s=jitter or None)
            req = translate(spec)
            if req.architecture != arch or any("whole noise budget" in w for w in req.warnings):
                continue
            spec.power_budget_w = float(f"{req.power_floor_w * rng.uniform(3, 30):.3g}")
            out.append((f"past-{arch}-{made + 1:02d}", spec))
            made += 1
    return out


def build_history(db: DesignDB, corpus: list[tuple[str, SystemSpec]], budget: int = 60, method: str = "tpe",
                  log=print) -> dict:
    """Optimise every past spec, storing each simulation and the verified Pareto designs. Idempotent."""
    for name, spec in corpus:
        req = translate(spec)
        key = db.add_spec(name, spec, req)
        problem = Problem(req, jitter_s=spec.clock_jitter_s or 0.0)
        res = optimize(problem, method, budget, seed=0,
                       recorder=lambda d, m, key=key: db.add_sim(key, d, m, f"{method}-history"))
        for d in res["pareto"]:
            db.set_verified(key, d["design"], d["verified_dr_db"])
        db.commit()
        log(f"{name}: {req.architecture} BW {spec.signal_bandwidth_hz:g} Hz, DR {req.required_dr_db:.1f} dB, "
            f"{res['n_feasible']}/{budget} feasible, {len(res['pareto'])} verified")
    return db.stats()
