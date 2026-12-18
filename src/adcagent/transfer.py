"""Does history help? Cold start vs warm start (raw / physics-scaled) vs surrogate screening.

Protocol: the history holds only the synthetic past corpus; targets are the eval specs,
which are not in it. Every strategy runs TPE with the same budget and seeds; history-based
strategies only change which designs are simulated first. Metrics:

- ``sims_to_verified``: simulations until the first design that also clears the requirement
  + 0.5 dB on 5 unseen dies (budget + 1 if none) - "how soon is there something usable";
- hypervolume after 10 and after the full budget;
- best verified power at the end.
"""

from __future__ import annotations

import json
import statistics

from adcagent.history import DesignDB, transfer_designs
from adcagent.optimize import VERIFY_MARGIN_DB, VERIFY_SEEDS, Problem, optimize
from adcagent.spec import SystemSpec, translate
from adcagent.surrogate import Surrogate, fit, screen

STRATEGIES = ("cold", "warm_raw", "warm_scaled", "surrogate")


def _first_verified(problem: Problem, trials: list[dict], cache: dict) -> int | None:
    need = problem.req.required_dr_db + VERIFY_MARGIN_DB
    for i, t in enumerate(trials, start=1):
        if not t["feasible"]:
            continue
        key = json.dumps(t["design"], sort_keys=True)
        if key not in cache:
            design = problem.design_from_params(problem.params_from_design(t["design"]))
            cache[key] = problem.simulate(design, seeds=VERIFY_SEEDS)["dr_db"]
        if cache[key] >= need:
            return i
    return None


def initial_designs(strategy: str, db: DesignDB, problem: Problem, models: dict[str, Surrogate],
                    seed: int, n_screen: int = 8) -> list[dict]:
    if strategy == "cold":
        return []
    if strategy in ("warm_raw", "warm_scaled"):
        return transfer_designs(db, problem.req, mode=strategy.split("_")[1])
    if strategy == "surrogate":
        return screen(models[problem.req.architecture], problem, n_screen, seed=seed)
    raise ValueError(strategy)


def run(db: DesignDB, targets: list[tuple[str, dict]], strategies=STRATEGIES, budget: int = 30,
        seeds: int = 3, log=print) -> list[dict]:
    sims = db.sims()
    models = {arch: fit(sims, arch) for arch in ("sar", "dsm")}
    rows = []
    for name, spec_d in targets:
        spec = SystemSpec.from_dict(spec_d)
        problem = Problem(translate(spec), jitter_s=spec.clock_jitter_s or 0.0)
        cache: dict = {}
        for strategy in strategies:
            for seed in range(seeds):
                init = initial_designs(strategy, db, problem, models, seed)
                res = optimize(problem, "tpe", budget, seed=seed, n_startup=10, initial_designs=init)
                first = _first_verified(problem, res["trials"], cache)
                verified = [d["power_w"] for d in res["pareto"]]
                rows.append({
                    "target": name, "strategy": strategy, "seed": seed, "n_initial": len(init),
                    "sims_to_verified": first if first is not None else budget + 1,
                    "found": first is not None,
                    "hv_10": res["hv_curve"][min(9, len(res["hv_curve"]) - 1)],
                    "hv_end": res["hypervolume"],
                    "best_power_w": min(verified) if verified else None,
                })
            mine = [r for r in rows if r["target"] == name and r["strategy"] == strategy]
            log(f"{name:24s} {strategy:12s} sims-to-verified "
                f"{statistics.mean(r['sims_to_verified'] for r in mine):5.1f}  "
                f"HV@10 {statistics.mean(r['hv_10'] for r in mine):5.2f}  "
                f"HV@{budget} {statistics.mean(r['hv_end'] for r in mine):5.2f}")
    return rows


def table(rows: list[dict], budget: int) -> str:
    targets = sorted({r["target"] for r in rows}, key=[r["target"] for r in rows].index)
    strategies = [s for s in STRATEGIES if any(r["strategy"] == s for r in rows)]
    lines = ["| target | " + " | ".join(strategies) + " |", "|---" * (len(strategies) + 1) + "|"]

    def cell(rs):
        s2v = statistics.mean(r["sims_to_verified"] for r in rs)
        found = sum(r["found"] for r in rs)
        return f"{s2v:.1f} ({found}/{len(rs)})"

    for t in targets:
        lines.append(f"| {t} | " + " | ".join(
            cell([r for r in rows if r["target"] == t and r["strategy"] == s]) for s in strategies) + " |")
    lines.append("| **mean sims to first verified design** | " + " | ".join(
        f"**{statistics.mean(r['sims_to_verified'] for r in rows if r['strategy'] == s):.1f}**"
        for s in strategies) + " |")
    lines.append("| mean HV after 10 sims | " + " | ".join(
        f"{statistics.mean(r['hv_10'] for r in rows if r['strategy'] == s):.2f}" for s in strategies) + " |")
    lines.append(f"| mean HV after {budget} sims | " + " | ".join(
        f"{statistics.mean(r['hv_end'] for r in rows if r['strategy'] == s):.2f}" for s in strategies) + " |")
    return "\n".join(lines)
