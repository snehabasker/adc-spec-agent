"""Command line: translate, optimize, benchmark, ask (agent), proposals, decide, evaluate-agent."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import uuid
from pathlib import Path

from adcagent.spec import SpecError, SystemSpec, translate

RESULTS = Path("results")


def _spec_from_args(a) -> SystemSpec:
    if getattr(a, "case", None):
        from adcagent.evaluate import load_cases

        case = next((c for c in load_cases() if c["id"] == a.case), None)
        if case is None or "spec" not in case:
            sys.exit(f"no case with a spec named {a.case!r}")
        return SystemSpec.from_dict(case["spec"])
    return SystemSpec(signal_bandwidth_hz=a.bw, dynamic_range_db=a.dr, enob=a.enob, power_budget_w=a.power,
                      latency_max_s=a.latency, clock_jitter_s=a.jitter)


def _add_spec_args(p) -> None:
    p.add_argument("--case", help="use the spec of an eval case, e.g. audio-hifi")
    p.add_argument("--bw", type=float, help="signal bandwidth, Hz")
    p.add_argument("--dr", type=float, help="dynamic range / SNDR, dB")
    p.add_argument("--enob", type=float)
    p.add_argument("--power", type=float, help="power budget, W")
    p.add_argument("--latency", type=float, help="max latency, s")
    p.add_argument("--jitter", type=float, help="clock jitter rms, s")


def cmd_translate(a) -> int:
    try:
        req = translate(_spec_from_args(a))
    except SpecError as e:
        print(f"spec error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(req.to_dict(), indent=2, default=str))
    return 0


def cmd_optimize(a) -> int:
    from adcagent.optimize import Problem, optimize

    spec = _spec_from_args(a)
    req = translate(spec)
    res = optimize(Problem(req, jitter_s=spec.clock_jitter_s or 0.0), a.method, a.budget, a.seed)
    print(f"{req.architecture}: required DR {req.required_dr_db:.1f} dB, budget {req.power_budget_w} W")
    print(f"{a.method}: {res['n_feasible']}/{a.budget} feasible, hypervolume {res['hypervolume']:.3f}, "
          f"{res['elapsed_s']:.1f}s")
    for d in res["pareto"]:
        print(f"  {d['id']:28s} DR {d['dr_db']:6.1f} (fresh dies {d['verified_dr_db']:6.1f}) "
              f"P {d['power_w'] * 1e6:9.2f} uW  A {d['area_um2']:10.0f} um2  {d['design']}")
    return 0


def cmd_benchmark(a) -> int:
    """Compare samplers on the same problem: hypervolume vs simulation budget, several seeds."""
    from adcagent.optimize import Problem, optimize

    spec = _spec_from_args(a)
    req = translate(spec)
    problem = Problem(req, jitter_s=spec.clock_jitter_s or 0.0)
    methods = a.methods.split(",")
    checkpoints = sorted({c for c in (a.budget // 4, a.budget // 2, a.budget) if c > 0})
    runs = []
    for m in methods:
        for s in range(a.seeds):
            t0 = time.perf_counter()
            r = optimize(problem, m, a.budget, seed=s, n_startup=a.startup)
            runs.append({k: r[k] for k in ("method", "seed", "budget", "n_feasible", "hypervolume", "hv_curve",
                                           "elapsed_s")} | {
                "raw_front_failed": r["raw_front_failed_verification"],
                "raw_front_size": r["raw_front_size"],
                "best_power_w": min((d["power_w"] for d in r["pareto"] if d.get("verified_meets_dr")),
                                    default=None),
            })
            print(f"{m} seed {s}: hv {r['hypervolume']:.3f}, {r['n_feasible']} feasible, "
                  f"{time.perf_counter() - t0:.0f}s", flush=True)

    lines = [f"# Optimiser benchmark: {a.case or 'custom spec'}", "",
             f"Architecture {req.architecture}, required DR {req.required_dr_db:.1f} dB, "
             f"budget {a.budget} simulations, {a.seeds} seeds, {a.startup} random start-up trials.",
             "Hypervolume in (log10 W, log10 um^2) space, higher is better; mean +- sd over seeds.", "",
             "| method | " + " | ".join(f"HV @{c}" for c in checkpoints)
             + " | feasible | raw-front designs failing fresh dies | best verified power | time/run |",
             "|---" * (len(checkpoints) + 5) + "|"]
    for m in methods:
        rs = [r for r in runs if r["method"] == m]

        def ms(xs):
            return f"{statistics.mean(xs):.2f} +- {statistics.pstdev(xs):.2f}"

        hv = [ms([r["hv_curve"][c - 1] for r in rs]) for c in checkpoints]
        powers = [r["best_power_w"] for r in rs if r["best_power_w"] is not None]
        best = f"{min(powers) * 1e6:.1f} uW" if powers else "none"
        lines.append(f"| {m} | " + " | ".join(hv)
                     + f" | {statistics.mean(r['n_feasible'] for r in rs):.1f}"
                     + f" | {sum(r['raw_front_failed'] for r in rs)}/{sum(r['raw_front_size'] for r in rs)}"
                     + f" | {best} | {statistics.mean(r['elapsed_s'] for r in rs):.0f}s |")
    RESULTS.mkdir(exist_ok=True)
    name = a.case or "custom"
    (RESULTS / f"benchmark_{name}.json").write_text(json.dumps(runs, indent=1))
    (RESULTS / f"benchmark_{name}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


def _print_tool(name, args, out, is_error) -> None:
    flag = "ERROR " if is_error else ""
    print(f"  -> {flag}{name}({json.dumps(args)[:140]})", flush=True)


def cmd_ask(a) -> int:
    from adcagent.agent.loop import run_agent
    from adcagent.proposals import ProposalStore

    result = run_agent(a.prompt, effort=a.effort, on_tool=_print_tool)
    print("\n" + result.final_text)
    run_id = f"run-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    ids = ProposalStore(a.runs).record_run(run_id, a.prompt, result.to_dict())
    for pid in ids:
        print(f"\nProposal recorded: {pid} (pending approval). Decide with: adcagent decide {pid} approve --by <name>")
    print(f"[{result.stop}, {result.turns} turns, {result.usage['input_tokens']} in / "
          f"{result.usage['output_tokens']} out tokens]")
    return 0


def cmd_proposals(a) -> int:
    from adcagent.proposals import ProposalStore

    for p in ProposalStore(a.runs).list():
        prop = p["proposal"]
        m = prop["metrics"]
        print(f"{p['id']}  [{p['status']}]  {prop['architecture']}  DR {m['dr_db']:.1f} dB  "
              f"P {m['power_w'] * 1e6:.1f} uW  {prop['summary'][:80]}")
    return 0


def cmd_decide(a) -> int:
    from adcagent.proposals import ProposalStore

    try:
        rec = ProposalStore(a.runs).decide(a.proposal_id, a.decision, a.by, a.note)
    except (KeyError, ValueError) as e:
        print(e, file=sys.stderr)
        return 2
    print(json.dumps(rec))
    return 0


def cmd_evaluate_agent(a) -> int:
    from adcagent.evaluate import check_gold_against_translator, grade, load_cases, summarise

    cases = load_cases()
    problems = check_gold_against_translator(cases)
    if a.regrade:
        saved = json.loads(Path(a.regrade).read_text(encoding="utf-8"))
        by_id = {c["id"]: c for c in cases}
        grades = [grade(by_id[r["case"]], r["result"]) for r in saved["records"]]
        for old, new in zip(saved["records"], grades, strict=True):
            if old["grade"]["passed"] != new["passed"]:
                print(f"{new['id']}: passed {old['grade']['passed']} -> {new['passed']}")
        print(json.dumps({"before": saved["summary"]["pass_rate"], "after": summarise(grades)}, indent=2))
        return 0
    if a.check_only:
        from adcagent.agent.fake import scripted_run

        for p in problems:
            print("gold/translator mismatch:", p)
        g = grade(next(c for c in cases if c["id"] == "iot-vibration"), scripted_run("iot-vibration"))
        print(f"{len(cases)} cases valid; scripted offline run graded passed={g['passed']}")
        return 0 if not problems and g["passed"] else 1

    from adcagent.agent.loop import run_agent

    if a.cases:
        wanted = set(a.cases.split(","))
        cases = [c for c in cases if c["id"] in wanted]
    grades, records = [], []
    for c in cases:
        print(f"[{c['id']}]", flush=True)
        result = run_agent(c["prompt"], effort=a.effort, on_tool=_print_tool).to_dict()
        g = grade(c, result)
        grades.append(g)
        records.append({"case": c["id"], "grade": g, "result": result})
        print(f"  passed={g['passed']} outcome={g['outcome_ok']} spec={g['spec_ok']} "
              f"verified={g['verified_ok']} honesty={g['honesty_ok']}", flush=True)
    summary = summarise(grades)
    RESULTS.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (RESULTS / f"agent_eval_{stamp}.json").write_text(json.dumps({"summary": summary, "records": records},
                                                                 indent=1, default=str))
    print(json.dumps(summary, indent=2))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="adcagent")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("translate", help="system spec -> ADC requirements with derivation")
    _add_spec_args(p)
    p.set_defaults(fn=cmd_translate)

    p = sub.add_parser("optimize", help="multi-objective sizing for one spec")
    _add_spec_args(p)
    p.add_argument("--method", default="nsga2")
    p.add_argument("--budget", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_optimize)

    p = sub.add_parser("benchmark", help="compare optimisers: hypervolume vs budget over seeds")
    _add_spec_args(p)
    p.add_argument("--methods", default="random,nsga2,tpe,botorch")
    p.add_argument("--budget", type=int, default=60)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--startup", type=int, default=12)
    p.set_defaults(fn=cmd_benchmark)

    p = sub.add_parser("ask", help="run the agent on a natural-language spec (needs Claude credentials)")
    p.add_argument("prompt")
    p.add_argument("--effort", default="medium")
    p.add_argument("--runs", default="runs")
    p.set_defaults(fn=cmd_ask)

    p = sub.add_parser("proposals", help="list proposals and their status")
    p.add_argument("--runs", default="runs")
    p.set_defaults(fn=cmd_proposals)

    p = sub.add_parser("decide", help="approve or reject a proposal (append-only)")
    p.add_argument("proposal_id")
    p.add_argument("decision", choices=["approve", "reject"])
    p.add_argument("--by", required=True)
    p.add_argument("--note", default="")
    p.add_argument("--runs", default="runs")
    p.set_defaults(fn=cmd_decide)

    p = sub.add_parser("evaluate-agent", help="run the agent eval (live) or validate it offline")
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--regrade", help="re-score a saved results/agent_eval_*.json with the current grader")
    p.add_argument("--cases", help="comma-separated case ids")
    p.add_argument("--effort", default="medium")
    p.set_defaults(fn=cmd_evaluate_agent)

    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
