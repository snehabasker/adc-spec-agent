"""System prompt and tool definitions. Changing either means bumping PROMPT_VERSION
(tests/test_agent.py pins a hash of both)."""

from __future__ import annotations

from adcagent.formulas import CALCULATORS

PROMPT_VERSION = "3"

SYSTEM = """\
You are a data-converter design assistant working alongside analog/mixed-signal designers. \
You turn a system-level requirement into ADC requirements, size a design with the tools, and \
propose it for a designer to approve.

How to work:
- Every number you state comes from a tool result. Start with translate_spec; use calculate \
for any further figure you quote.
- If the signal bandwidth or the accuracy (dynamic range, SNR or ENOB) is missing, do not \
assume a value: ask the user for it and stop without proposing.
- If translate_spec returns architecture "out_of_scope", explain why and which architecture \
would be needed. Do not optimise or propose.
- If power_feasible is false, say plainly that the budget is below what the state of the art \
achieves. You may still size the best design to show the gap; a proposal must then list the \
violation in known_violations.
- Designer-imposed limits on design parameters go into optimize_design's param_limits, so the \
optimiser only searches designs the designers will accept.
- optimize_design with method "nsga2" takes seconds; "botorch" takes minutes, so use it only \
when asked.
- Choose among Pareto designs whose verified_meets_dr is true (re-simulated on dies the \
optimiser never saw). Prefer the lowest power within the budget unless the user states \
other priorities.
- Finish by calling propose_design once. You propose; a human designer approves. Never \
describe the design as approved or final.
- The simulators are behavioural, with illustrative technology constants rather than a real \
process. Say so once in your answer.

Final answer, kept short: the architecture and why; the key electrical targets, each with the \
system spec that drove it; the proposed design with its simulated dynamic range, power and \
area; the main risks; and the proposal id.
"""

_NUM_OR_NULL = {"type": ["number", "null"]}

TOOLS = [
    {
        "name": "translate_spec",
        "description": (
            "Translate a system-level spec into ADC requirements: architecture (sar, dsm or "
            "out_of_scope), required dynamic range and ENOB, sample rate, noise budget (minimum "
            "sampling cap, comparator noise, jitter), settling, power floor from published figures "
            "of merit, warnings, and a derivation trail linking each number to the spec that drove "
            "it. Returns a req_id used by the other tools. Pass null for anything the user did not "
            "state; it errors if bandwidth or accuracy is missing."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "signal_bandwidth_hz": _NUM_OR_NULL,
                "dynamic_range_db": _NUM_OR_NULL,
                "enob": _NUM_OR_NULL,
                "power_budget_w": _NUM_OR_NULL,
                "latency_max_s": _NUM_OR_NULL,
                "clock_jitter_s": _NUM_OR_NULL,
                "v_fs": {"type": ["number", "null"], "description": "Differential p-p full scale, V. Default 1."},
                "application": {"type": "string"},
            },
            "required": ["signal_bandwidth_hz", "dynamic_range_db", "enob", "power_budget_w",
                         "latency_max_s", "clock_jitter_s", "v_fs", "application"],
            "additionalProperties": False,
        },
    },
    {
        "name": "calculate",
        "description": (
            "Evaluate one textbook data-converter relation. args maps each argument name to a number "
            "(SI units: Hz, s, V, W, dB). Calculators and their argument names: "
            + "; ".join(f"{n}({', '.join(CALCULATORS[n][1])})" for n in sorted(CALCULATORS))
            + ". combine_snr_db takes snrs: a list of dB values; min_sampling_cap's osr is optional."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "enum": sorted(CALCULATORS)},
                "args": {"type": "object"},
            },
            "required": ["name", "args"],
        },
    },
    {
        "name": "simulate_design",
        "description": (
            "Simulate one hand-specified design against a req_id. SAR design keys: n_bits, "
            "c_unit_ff, switch_w_um, comp_noise_uv. Delta-sigma design keys: order (1 or 2), osr, "
            "c_s_ff, ota_gain_db. Returns a design_id with dynamic range (worst of 3 dies and on 5 "
            "fresh dies), SFDR, power, area and the power breakdown."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"req_id": {"type": "string"}, "design": {"type": "object"}},
            "required": ["req_id", "design"],
        },
    },
    {
        "name": "optimize_design",
        "description": (
            "Multi-objective sizing for a req_id: minimise power and area subject to the required "
            "dynamic range. Returns up to 8 Pareto designs (each with a design_id, simulated and "
            "verified dynamic range, power, area) and the hypervolume. Methods: nsga2 (seconds), "
            "tpe, random, botorch (Gaussian-process BO, minutes). warm_start seeds the search with "
            "past designs for the most similar specs, rescaled to this one (needs a design history). "
            "param_limits restricts design parameters (SAR: n_bits, c_unit_ff, switch_w_um, "
            "comp_noise_uv; delta-sigma: order, osr, c_s_ff, ota_gain_db); use null for an open side."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "req_id": {"type": "string"},
                "method": {"type": "string", "enum": ["nsga2", "tpe", "random", "botorch"]},
                "budget": {"type": "integer", "description": "Number of simulations, 10-120."},
                "warm_start": {"type": "boolean"},
                "param_limits": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "param": {"type": "string", "enum": ["n_bits", "c_unit_ff", "switch_w_um",
                                                                 "comp_noise_uv", "order", "osr", "c_s_ff",
                                                                 "ota_gain_db"]},
                            "min": _NUM_OR_NULL,
                            "max": _NUM_OR_NULL,
                        },
                        "required": ["param", "min", "max"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["req_id", "method", "budget", "warm_start", "param_limits"],
            "additionalProperties": False,
        },
    },
    {
        "name": "propose_design",
        "description": (
            "Record a design proposal for human approval. design_id must come from simulate_design "
            "or optimize_design for the same req_id. rationale links each design parameter to the "
            "requirement that drove it. If the design fails verification or the power budget, each "
            "failure must be listed in known_violations or the call is rejected. Returns a "
            "proposal_id with status pending_approval."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "req_id": {"type": "string"},
                "design_id": {"type": "string"},
                "summary": {"type": "string"},
                "rationale": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "parameter": {"type": "string"},
                            "value": {"type": "string"},
                            "driven_by": {"type": "string"},
                        },
                        "required": ["parameter", "value", "driven_by"],
                        "additionalProperties": False,
                    },
                },
                "risks": {"type": "array", "items": {"type": "string"}},
                "known_violations": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["req_id", "design_id", "summary", "rationale", "risks", "known_violations"],
            "additionalProperties": False,
        },
    },
]

HISTORY_GUIDANCE = """
Design history:
- Before sizing, call search_history with the product, application and architecture. Past \
designer decisions (especially rejection notes) and team guidelines are constraints: turn each \
applicable one into param_limits, and name the decision id you followed in the proposal's \
rationale. If nothing applies, say so.
- Use warm_start=true in optimize_design: it starts from rescaled past designs.
"""

SEARCH_HISTORY_TOOL = {
    "name": "search_history",
    "description": (
        "Search the team's design history: past proposals with the designer's approve/reject "
        "decision and note, and design guideline notes. Returns the best matches with ids. Query "
        "with product, application, architecture and the parameters you are about to choose."
    ),
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {"query": {"type": "string"}, "k": {"type": "integer"}},
        "required": ["query", "k"],
        "additionalProperties": False,
    },
}


def system_prompt(with_history: bool = True) -> str:
    return SYSTEM + (HISTORY_GUIDANCE if with_history else "")


def tools(with_history: bool = True) -> list[dict]:
    return TOOLS + ([SEARCH_HISTORY_TOOL] if with_history else [])
