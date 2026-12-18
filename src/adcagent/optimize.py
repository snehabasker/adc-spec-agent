"""Multi-objective sizing: minimise power and area subject to the dynamic-range requirement.

Objectives are log10(power W) and log10(area um^2); the constraint is
``required_dr - simulated_dr <= 0``, where simulated DR is the worst of several
mismatch/noise seeds (a cheap robustness margin). Methods share one Optuna interface so
the comparison is only about the sampler:

- ``random``  - RandomSampler (baseline)
- ``nsga2``   - NSGA-II, constrained-domination
- ``tpe``     - multivariate TPE with constraints
- ``botorch`` - Gaussian-process BO (qLogNEHVI via optuna-integration's BoTorchSampler)

The optimiser only ever sees seeds 0-2 and pushes designs onto the constraint boundary for
exactly those dies, where they often fail on others. So the reported front is built from
feasible designs that also pass on 5 fresh dies with a 0.5 dB guard band ("verified_dr_db"); raw-front designs that
fail are counted in ``raw_front_failed_verification``.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import optuna

from adcagent.sim.dsm import DsmDesign, simulate_dsm
from adcagent.sim.sar import SarDesign, simulate_sar
from adcagent.spec import AdcRequirements

optuna.logging.set_verbosity(optuna.logging.WARNING)

METHODS = ("random", "nsga2", "tpe", "botorch")
OPT_SEEDS = (0, 1, 2)
VERIFY_SEEDS = (100, 101, 102, 103, 104)
# Guard band for die-to-die spread: a design that clears the requirement by 0.05 dB on five
# dies is a coin flip on the next five. Verification must clear it by this much.
VERIFY_MARGIN_DB = 0.5
AREA_REF_UM2 = 1e7  # 10 mm^2 hypervolume reference


@dataclass
class Problem:
    req: AdcRequirements
    jitter_s: float = 0.0
    # Designer-imposed limits on design parameters, e.g. {"osr": (None, 256), "switch_w_um": (None, 200)}
    limits: dict[str, tuple[float | None, float | None]] = field(default_factory=dict)

    @property
    def power_ref_w(self) -> float:
        base = max(x for x in (self.req.power_budget_w, self.req.power_floor_w, 1e-6) if x is not None)
        return 100 * base

    def ranges(self) -> dict[str, tuple[float, float, str]]:
        """Search space as trial-parameter name -> (low, high, kind), designer limits applied."""
        r = self.req
        if r.architecture == "sar":
            space = {
                "n_bits": (max(6, r.n_bits - 1), min(16, r.n_bits + 2), "int"),
                "c_unit_ff": (0.05, 100.0, "log"),
                "switch_w_um": (0.5, 2000.0, "log"),
                "comp_noise_uv": (5.0, 3000.0, "log"),
            }
        elif r.architecture == "dsm":
            space = {
                "order": (1, 2, "int"),
                "osr_log2": (4, 9, "int"),
                "c_s_ff": (10.0, 1e5, "log"),
                "ota_gain_db": (30.0, 90.0, "lin"),
            }
        else:
            raise ValueError(f"cannot optimise architecture {r.architecture!r}")
        for name, (lo, hi) in self.limits.items():
            key = "osr_log2" if name == "osr" else name
            if key not in space:
                raise ValueError(f"unknown {r.architecture} parameter {name!r}")
            if key == "osr_log2":
                lo = None if lo is None else math.ceil(math.log2(lo))
                hi = None if hi is None else math.floor(math.log2(hi))
            s_lo, s_hi, kind = space[key]
            new_lo = s_lo if lo is None else max(s_lo, lo)
            new_hi = s_hi if hi is None else min(s_hi, hi)
            if kind == "int":
                new_lo, new_hi = math.ceil(new_lo), math.floor(new_hi)
            if new_lo > new_hi:
                raise ValueError(f"limits on {name!r} leave an empty range")
            space[key] = (new_lo, new_hi, kind)
        return space

    def suggest(self, trial: optuna.Trial) -> SarDesign | DsmDesign:
        p = {}
        for name, (lo, hi, kind) in self.ranges().items():
            if kind == "int":
                p[name] = trial.suggest_int(name, lo, hi)
            else:
                p[name] = trial.suggest_float(name, lo, hi, log=kind == "log")
        return self.design_from_params(p)

    def design_from_params(self, p: dict) -> SarDesign | DsmDesign:
        if self.req.architecture == "sar":
            return SarDesign(int(p["n_bits"]), p["c_unit_ff"], p["switch_w_um"], p["comp_noise_uv"])
        return DsmDesign(int(p["order"]), 2 ** int(p["osr_log2"]), p["c_s_ff"], p["ota_gain_db"])

    def params_from_design(self, design: dict) -> dict:
        """Map a design dict onto this problem's trial parameters, clipped into its search space."""
        d = dict(design)
        if "osr" in d:
            d["osr_log2"] = round(math.log2(d.pop("osr")))
        out = {}
        for name, (lo, hi, kind) in self.ranges().items():
            v = min(max(d[name], lo), hi)
            out[name] = int(round(v)) if kind == "int" else float(v)
        return out

    def simulate(self, design, seeds=OPT_SEEDS) -> dict:
        r = self.req
        if isinstance(design, SarDesign):
            return simulate_sar(design, fs=r.fs_hz, v_fs=r.v_fs, f_in=r.signal_bandwidth_hz,
                                jitter_s=self.jitter_s, seeds=seeds)
        return simulate_dsm(design, bw=r.signal_bandwidth_hz, v_fs=r.v_fs, jitter_s=self.jitter_s, seeds=seeds)


def _make_sampler(method: str, seed: int, n_startup: int):
    def constraints(trial):
        return [trial.user_attrs["violation_db"]]

    if method == "random":
        return optuna.samplers.RandomSampler(seed=seed)
    if method == "nsga2":
        return optuna.samplers.NSGAIISampler(seed=seed, population_size=max(8, n_startup),
                                             constraints_func=constraints)
    if method == "tpe":
        return optuna.samplers.TPESampler(seed=seed, multivariate=True, n_startup_trials=n_startup,
                                          constraints_func=constraints)
    if method == "botorch":
        from optuna_integration import BoTorchSampler

        return BoTorchSampler(seed=seed, n_startup_trials=n_startup, constraints_func=constraints,
                              candidates_func=light_qlognehvi_candidates)
    raise ValueError(f"unknown method {method!r}; choose from {METHODS}")


def light_qlognehvi_candidates(train_x, train_obj, train_con, bounds, pending_x):
    """Constrained qLogNEHVI, as optuna-integration's default but with a CPU-sized inner optimiser.

    The default (256 MC samples, 20 restarts x 1024 raw samples) costs ~17 s per step on a
    laptop CPU; these settings are ~10x cheaper. One GP models both objectives and the
    constraint; Optuna passes objectives as maximise and constraints as <= 0 feasible.
    """
    import torch
    from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement
    from botorch.acquisition.multi_objective.objective import IdentityMCMultiOutputObjective
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.models.transforms import Standardize
    from botorch.optim import optimize_acqf
    from botorch.sampling import SobolQMCNormalSampler
    from botorch.utils.transforms import normalize, unnormalize
    from gpytorch.mlls import ExactMarginalLogLikelihood

    n_obj = train_obj.size(-1)
    train_y = train_obj if train_con is None else torch.cat([train_obj, train_con], dim=-1)
    n_con = 0 if train_con is None else train_con.size(-1)
    x = normalize(train_x, bounds=bounds)
    model = SingleTaskGP(x, train_y, outcome_transform=Standardize(m=train_y.shape[-1]))
    fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
    kwargs = {}
    if n_con:
        kwargs = {
            "objective": IdentityMCMultiOutputObjective(outcomes=list(range(n_obj))),
            "constraints": [lambda z, i=i: z[..., n_obj + i] for i in range(n_con)],
        }
    acqf = qLogNoisyExpectedHypervolumeImprovement(
        model=model,
        ref_point=(train_obj.min(dim=0).values - 1e-8).tolist(),
        X_baseline=x,
        prune_baseline=True,
        sampler=SobolQMCNormalSampler(sample_shape=torch.Size([64])),
        X_pending=None if pending_x is None else normalize(pending_x, bounds=bounds),
        **kwargs,
    )
    unit = torch.zeros_like(bounds)
    unit[1] = 1
    cand, _ = optimize_acqf(acqf, bounds=unit, q=1, num_restarts=4, raw_samples=256,
                            options={"batch_limit": 4, "maxiter": 60})
    return unnormalize(cand.detach(), bounds=bounds)


def pareto_front(points: list[tuple[float, float]]) -> list[int]:
    """Indices of non-dominated points (both objectives minimised)."""
    idx = []
    for i, (a, b) in enumerate(points):
        dominated = any(
            (c <= a and d <= b) and (c < a or d < b) for j, (c, d) in enumerate(points) if j != i
        )
        if not dominated:
            idx.append(i)
    return idx


def hypervolume_2d(points: list[tuple[float, float]], ref: tuple[float, float]) -> float:
    pts = sorted({p for p in points if p[0] < ref[0] and p[1] < ref[1]})
    hv, best_y = 0.0, ref[1]
    for x, y in pts:
        if y < best_y:
            hv += (ref[0] - x) * (best_y - y)
            best_y = y
    return hv


def optimize(problem: Problem, method: str = "nsga2", budget: int = 60, seed: int = 0,
             n_startup: int = 12, top_k: int = 8, verify: bool = True, max_verify: int = 24,
             initial_designs: list[dict] | None = None, recorder=None) -> dict:
    """Run one optimiser; return the trial history, hypervolume curve and verified Pareto designs.

    ``initial_designs`` are evaluated first (warm start), in order, before the sampler takes
    over; they count against ``budget``. ``recorder(design, metrics)`` sees every simulation.
    """
    sampler = _make_sampler(method, seed, n_startup)
    study = optuna.create_study(directions=["minimize", "minimize"], sampler=sampler)
    for d in (initial_designs or [])[:budget]:
        study.enqueue_trial(problem.params_from_design(d), skip_if_exists=True)
    req_dr = problem.req.required_dr_db

    def objective(trial):
        design = problem.suggest(trial)
        m = problem.simulate(design)
        trial.set_user_attr("violation_db", req_dr - m["dr_db"])
        trial.set_user_attr("metrics", {k: m[k] for k in ("dr_db", "enob", "sfdr_db", "power_w", "area_um2")})
        trial.set_user_attr("design", m["design"])
        if recorder is not None:
            recorder(m["design"], m)
        return math.log10(m["power_w"]), math.log10(m["area_um2"])

    t0 = time.perf_counter()
    study.optimize(objective, n_trials=budget)
    elapsed = time.perf_counter() - t0

    ref = (math.log10(problem.power_ref_w), math.log10(AREA_REF_UM2))
    feasible_pts, curve = [], []
    for tr in study.trials:
        if tr.user_attrs["violation_db"] <= 0:
            feasible_pts.append((tr.number, tuple(tr.values)))
        curve.append(hypervolume_2d([p for _, p in feasible_pts], ref))

    unique, seen = [], set()  # samplers can re-propose an identical design
    for number, p in feasible_pts:
        if p not in seen:
            seen.add(p)
            unique.append((number, p))
    raw_front = {unique[i][0] for i in pareto_front([p for _, p in unique])}

    def entry_for(number):
        tr = study.trials[number]
        e = {
            "id": f"{problem.req.architecture}-{method}-s{seed}-t{number}",
            "trial": number,
            "design": tr.user_attrs["design"],
            **tr.user_attrs["metrics"],
        }
        if problem.req.power_budget_w is not None:
            e["meets_power_budget"] = e["power_w"] <= problem.req.power_budget_w
        return e

    front_failed = 0
    if verify:
        # Designs on the constraint boundary for the optimiser's dies often fail on fresh ones.
        # Verify feasible designs in power order and build the front from those that pass.
        candidates = sorted(unique, key=lambda x: x[1][0])[:max_verify]
        passed = []
        for number, p in candidates:
            e = entry_for(number)
            design = (SarDesign.from_dict if problem.req.architecture == "sar" else DsmDesign.from_dict)(e["design"])
            e["verified_dr_db"] = problem.simulate(design, seeds=VERIFY_SEEDS)["dr_db"]
            e["verified_meets_dr"] = e["verified_dr_db"] >= req_dr + VERIFY_MARGIN_DB
            if e["verified_meets_dr"]:
                passed.append((e, p))
            elif number in raw_front:
                front_failed += 1
        keep = pareto_front([p for _, p in passed])
        designs = sorted((passed[i][0] for i in keep), key=lambda e: e["power_w"])
    else:
        designs = sorted((entry_for(n) for n in raw_front), key=lambda e: e["power_w"])
    if len(designs) > top_k:  # keep spread: evenly spaced along the power axis
        step = (len(designs) - 1) / (top_k - 1)
        designs = [designs[round(i * step)] for i in range(top_k)]

    return {
        "method": method,
        "seed": seed,
        "budget": budget,
        "n_feasible": len(feasible_pts),
        "hypervolume": curve[-1] if curve else 0.0,
        "hv_curve": curve,
        "hv_ref": ref,
        "elapsed_s": elapsed,
        "trials": [{"design": tr.user_attrs["design"], **tr.user_attrs["metrics"],
                    "feasible": tr.user_attrs["violation_db"] <= 0} for tr in study.trials],
        "raw_front_size": len(raw_front),
        "raw_front_failed_verification": front_failed,
        "pareto": designs,
    }
