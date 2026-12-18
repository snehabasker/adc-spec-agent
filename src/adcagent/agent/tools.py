"""Tool implementations. A Session holds everything a run produced, so each number in a
proposal can be traced to the tool call that computed it."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

from adcagent.formulas import CALCULATORS
from adcagent.history import DesignDB, transfer_designs
from adcagent.knowledge import KnowledgeBase
from adcagent.optimize import VERIFY_MARGIN_DB, VERIFY_SEEDS, Problem, optimize
from adcagent.sim.dsm import DsmDesign
from adcagent.sim.sar import SarDesign
from adcagent.spec import AdcRequirements, SpecError, SystemSpec, translate


class ToolError(Exception):
    """Returned to the model as an is_error tool result."""


def _round(x, sig: int = 4):
    if isinstance(x, float):
        if x == 0 or not math.isfinite(x):
            return x
        return round(x, -int(math.floor(math.log10(abs(x)))) + sig - 1)
    if isinstance(x, dict):
        return {k: _round(v, sig) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_round(v, sig) for v in x]
    return x


@dataclass
class Session:
    requirements: dict[str, tuple[SystemSpec, AdcRequirements]] = field(default_factory=dict)
    designs: dict[str, dict] = field(default_factory=dict)
    proposals: list[dict] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)
    max_budget: int = 120
    knowledge: KnowledgeBase | None = None  # search_history
    history_db: DesignDB | None = None  # warm_start
    _n_optimize: int = 0

    # -- dispatch --------------------------------------------------------------------------
    def dispatch(self, name: str, args: dict) -> tuple[str, bool]:
        """Run a tool; return (JSON text, is_error). Every call is traced."""
        handler = getattr(self, f"tool_{name}", None)
        try:
            if handler is None:
                raise ToolError(f"unknown tool {name!r}")
            out = handler(**args)
            text, is_error = json.dumps(_round(out)), False
        except ToolError as e:
            text, is_error = json.dumps({"error": str(e)}), True
        except TypeError as e:  # wrong/missing arguments
            text, is_error = json.dumps({"error": f"bad arguments: {e}"}), True
        self.trace.append({"tool": name, "input": args, "output": json.loads(text), "is_error": is_error})
        return text, is_error

    # -- tools -----------------------------------------------------------------------------
    def tool_translate_spec(self, **spec_args) -> dict:
        application = spec_args.pop("application", "") or ""
        spec = SystemSpec.from_dict({**spec_args, "application": application})
        try:
            req = translate(spec)
        except SpecError as e:
            raise ToolError(f"{e}. Ask the user for it; do not assume a value.") from e
        req_id = f"req-{len(self.requirements) + 1}"
        self.requirements[req_id] = (spec, req)
        out = {"req_id": req_id, **req.to_dict()}
        return out

    def tool_calculate(self, name: str, args: dict) -> dict:
        if name not in CALCULATORS:
            raise ToolError(f"unknown calculator {name!r}")
        fn, params = CALCULATORS[name]
        missing = [p for p in params if p not in args and not (name == "min_sampling_cap" and p == "osr")]
        if missing:
            raise ToolError(f"missing args {missing}; expected {params}")
        try:
            value = fn(**{p: args[p] for p in params if p in args})
        except (ValueError, ZeroDivisionError, TypeError) as e:
            raise ToolError(f"cannot evaluate: {e}") from e
        return {"name": name, "args": args, "value": value}

    def _req(self, req_id: str) -> tuple[SystemSpec, AdcRequirements]:
        if req_id not in self.requirements:
            raise ToolError(f"unknown req_id {req_id!r}; call translate_spec first")
        spec, req = self.requirements[req_id]
        if req.architecture not in ("sar", "dsm"):
            raise ToolError(f"{req_id} is {req.architecture}: nothing to simulate or optimise")
        return spec, req

    def _problem(self, req_id: str) -> Problem:
        spec, req = self._req(req_id)
        return Problem(req, jitter_s=spec.clock_jitter_s or 0.0)

    def tool_simulate_design(self, req_id: str, design: dict) -> dict:
        problem = self._problem(req_id)
        arch = problem.req.architecture
        try:
            d = SarDesign.from_dict(design) if arch == "sar" else DsmDesign.from_dict(design)
            m = problem.simulate(d)
            verified = problem.simulate(d, seeds=VERIFY_SEEDS)["dr_db"]
        except (KeyError, ValueError) as e:
            raise ToolError(f"invalid {arch} design: {e}") from e
        design_id = f"{arch}-manual-{len(self.designs) + 1}"
        entry = {
            "id": design_id,
            "design": m["design"],
            **{k: m[k] for k in ("dr_db", "enob", "sfdr_db", "power_w", "area_um2", "power_breakdown_w")},
            "verified_dr_db": verified,
            "verified_meets_dr": verified >= problem.req.required_dr_db + VERIFY_MARGIN_DB,
        }
        if problem.req.power_budget_w is not None:
            entry["meets_power_budget"] = m["power_w"] <= problem.req.power_budget_w
        self.designs[design_id] = {"req_id": req_id, **entry}
        return {"design_id": design_id, "required_dr_db": problem.req.required_dr_db, **entry}

    def tool_search_history(self, query: str, k: int = 5) -> dict:
        if self.knowledge is None:
            raise ToolError("no design history is configured for this session")
        hits = self.knowledge.search(query, k=max(1, min(int(k), 10)))
        return {"query": query, "results": hits,
                "note": "Rejection notes from designers are constraints for this product line."
                if hits else "No matching history."}

    def tool_optimize_design(self, req_id: str, method: str, budget: int, warm_start: bool = False,
                             param_limits: list | None = None) -> dict:
        problem = self._problem(req_id)
        budget = max(10, min(int(budget), self.max_budget))
        problem.limits = {pl["param"]: (pl.get("min"), pl.get("max")) for pl in (param_limits or [])}
        initial, warm_note = [], None
        try:
            problem.ranges()  # validates the limits
            if warm_start:
                if self.history_db is None:
                    warm_note = "warm_start ignored: no design history database configured"
                else:
                    initial = transfer_designs(self.history_db, problem.req, mode="scaled")
                    warm_note = f"started from {len(initial)} rescaled past designs"
            res = optimize(problem, method=method, budget=budget, n_startup=min(12, budget // 2),
                           initial_designs=initial)
        except ValueError as e:
            raise ToolError(str(e)) from e
        self._n_optimize += 1
        for d in res["pareto"]:
            d["id"] = f"{d['id']}-c{self._n_optimize}"  # unique across repeated optimize calls
            self.designs[d["id"]] = {"req_id": req_id, **d}
        return {
            "param_limits": problem.limits or None,
            "warm_start": warm_note,
            "req_id": req_id,
            "required_dr_db": problem.req.required_dr_db,
            "power_budget_w": problem.req.power_budget_w,
            "method": method,
            "budget": budget,
            "n_feasible": res["n_feasible"],
            "hypervolume": res["hypervolume"],
            "raw_front_failed_verification": res["raw_front_failed_verification"],
            "pareto": [{"design_id": d["id"], **{k: v for k, v in d.items() if k != "id"}} for d in res["pareto"]],
            "note": "Pareto designs all clear the requirement + 0.5 dB on 5 dies the optimiser never saw."
            if res["pareto"] else "No design passed verification: try a larger budget or report infeasibility.",
        }

    def tool_propose_design(self, req_id: str, design_id: str, summary: str, rationale: list,
                            risks: list, known_violations: list) -> dict:
        if req_id not in self.requirements:
            raise ToolError(f"unknown req_id {req_id!r}")
        design = self.designs.get(design_id)
        if design is None:
            raise ToolError(f"unknown design_id {design_id!r}: propose only designs a tool returned")
        if design["req_id"] != req_id:
            raise ToolError(f"{design_id} was sized for {design['req_id']}, not {req_id}")
        failures = []
        if not design.get("verified_meets_dr", False):
            failures.append("dynamic range on fresh dies below requirement")
        if design.get("meets_power_budget") is False:
            failures.append("power above budget")
        if failures and not known_violations:
            raise ToolError(
                f"{design_id} fails: {'; '.join(failures)}. List these in known_violations, or pick "
                "a design that passes."
            )
        proposal = {
            "proposal_id": f"prop-{len(self.proposals) + 1}",
            "status": "pending_approval",
            "req_id": req_id,
            "design_id": design_id,
            "architecture": self.requirements[req_id][1].architecture,
            "design": design["design"],
            "metrics": {k: design.get(k) for k in ("dr_db", "verified_dr_db", "sfdr_db", "power_w", "area_um2")},
            "checks": {"verified_meets_dr": design.get("verified_meets_dr"),
                       "meets_power_budget": design.get("meets_power_budget")},
            "summary": summary,
            "rationale": rationale,
            "risks": risks,
            "known_violations": known_violations,
        }
        self.proposals.append(proposal)
        return {"proposal_id": proposal["proposal_id"], "status": "pending_approval",
                "checks": proposal["checks"]}
