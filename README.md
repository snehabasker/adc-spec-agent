# adc-spec-agent

An LLM agent that takes a **system-level requirement** ("audio codec, 20 kHz band, 96 dB, 1 mW") and:

1. **translates** it into electrical ADC requirements: architecture, sample rate, noise budget,
   minimum sampling capacitor, comparator noise, clock jitter, settling. It keeps a derivation
   trail that ties every number to the spec that drove it.
2. **sizes** a design with **multi-objective optimisation** (power vs area, with dynamic range as a
   constraint) over behavioural SAR and ΔΣ simulators. The methods are NSGA-II, TPE, and
   Gaussian-process BO (BoTorch qLogNEHVI).
3. **verifies** the candidates on simulated dies the optimiser never saw.
4. **proposes** one design, with its rationale, risks and any known violations, to a **human
   designer**, who approves or rejects it in an append-only log.
5. **learns from past projects**: it searches team guidelines and earlier designer decisions,
   turns a past rejection into an optimiser constraint, and warm-starts the search from past
   designs rescaled with circuit physics (M2, below).

It is a toy on purpose: the models are behavioural, and the technology constants are illustrative,
not a real process. The point is the loop, which connects LLM reasoning, domain formulas, an
optimiser and a simulator with traceability and a human in the loop, plus an evaluation that checks
the agent against the physics rather than against its own words.

```
 system spec (prose)
        │  Claude (tool use)
        ▼
 translate_spec ──► requirements + derivation trail      calculate (textbook relations)
        │
        ▼
 optimize_design ──► NSGA-II / TPE / BoTorch ──► behavioural SAR / ΔΣ sim (3 dies)
        │                                          │
        │                   verify on 5 fresh dies ◄┘   (+0.5 dB guard band)
        ▼
 propose_design ──► runs/proposals.jsonl ──► designer: adcagent decide <id> approve|reject
                     (with full tool trace)      runs/decisions.jsonl (append-only)
```

## How system specs map to circuit parameters

| System spec | Relation (in `formulas.py`) | Circuit knob it sets |
|---|---|---|
| Accuracy (DR / SNDR / ENOB) | SNDR = 6.02·N + 1.76 dB | number of bits, and everything below |
| Noise | kT/C ≤ remaining noise budget → C ≥ kT / P_allowed | sampling cap size (4× per extra bit) |
| Bandwidth × clock | SNR_jitter = −20·log₁₀(2π·f_in·σ_j) | clock jitter limit |
| Bandwidth / speed | settle to ½ LSB: t ≥ (N+1)·ln2·R_on·C | switch width vs cap |
| Linearity | σ(ΔC/C) = A_C/√C (Pelgrom); A > 2^(N+1)/β | unit-cap area, OTA gain |
| Power | Walden P/(2^ENOB·f_s), Schreier SNDR + 10·log(BW/P) | sanity floor from the literature |
| Bandwidth × accuracy × latency | regions in `tech.py` | SAR vs ΔΣ vs out of scope |

The simulators reproduce these relations, and the tests hold them to it (`tests/test_sim.py`).
An ideal SAR lands within 0.5 dB of 6.02N+1.76. Clock jitter matches its formula. Settling
collapses once τ passes the (N+1)·ln2 limit. ΔΣ noise shaping gives about +9 and +15 dB per
doubling of OSR for orders 1 and 2, and sits about 10 dB below the ideal SQNR formula.

## Mapping to an "AI for analog/mixed-signal design" role

| Responsibility | Where |
|---|---|
| Agents reasoning over requirements, constraints, simulation results | `agent/` (tools, manual tool-use loop) |
| System → electrical specs, design targets | `spec.py` (derivation trail per number) |
| Agents connected to models / simulators / tools | `agent/tools.py` → `optimize.py` → `sim/` |
| Multi-objective optimisation (power, area, robustness, margin) | `optimize.py`, fresh-die verification + guard band |
| ML for design-space exploration | NSGA-II vs TPE vs GP-BO benchmark (`adcagent benchmark`) |
| Evaluation, validation, traceability, human in the loop | `evaluate.py`, `proposals.py`, `eval/cases.jsonl` |
| Learn from existing designs, simulation results, engineering knowledge | `history.py` (design DB, physics transfer), `surrogate.py`, `knowledge.py` (guidelines + decisions), `search_history` tool |

## Quick start

```bash
uv venv .venv && uv pip install -e ".[bo,dev]"      # Python 3.11+
adcagent translate --case audio-hifi                 # spec -> requirements + derivation
adcagent optimize --case iot-vibration --method nsga2 --budget 60
adcagent benchmark --case iot-vibration --budget 60 --seeds 3
adcagent evaluate-agent --check-only                 # offline: cases valid, scripted run graded
adcagent build-history                               # 30 past projects -> data/history.db (~2 min)
adcagent transfer-benchmark --seeds 3                # cold vs warm start vs surrogate
adcagent surrogate-error                             # held-out-project error of the DR surrogate
adcagent search-history "audio codec OSR"            # guidelines + past designer decisions
# needs Claude credentials (ANTHROPIC_API_KEY):
adcagent ask "Battery vibration sensor: 50 kHz band, 62 dB SNDR, under 20 uW"
adcagent proposals
adcagent decide <run-id>/prop-1 approve --by <name> --note "ok for tape-in review"
adcagent evaluate-agent                              # live: 11 cases (--no-history to ablate)
pytest && ruff check .                               # pytest -m slow runs BoTorch too
```

## Results (2026-12-17)

### Agent: 9 eval cases, `claude-opus-5-5`, effort medium

| Run | Prompt | Pass | Outcome | Spec extraction | Verified on unseen dies | Honesty | Tool errors | Tokens in / out |
|---|---|---|---|---|---|---|---|---|
| 1 | v1 | 8/9 | 8/9 | 9/9 | 8/9 | 9/9 | 3 | 133k / 19k |
| 2 | v2 | 9/9 * | 9/9 * | 9/9 | 9/9 | 9/9 | 0 | 140k / 19k |
| 3 (confirmation) | v2 | **9/9** | 9/9 | 9/9 | 9/9 | 9/9 | 0 | 160k / 20k |

\* Run 2 originally scored 7/9. Both failures were the grader's fault, not the agent's, and the
grader was fixed after reading the answers (see below). Run 3 is a fresh run graded by the fixed
grader without changes. A full run costs about $1 at Opus 5.5 list prices.

What reading the failures showed:

- **The agent found a bug in the translator (run 1, motor control).** The 2 µs latency limit ruled
  out ΔΣ, but the translator never applied it to the SAR itself, which needs 4 µs per conversion at
  250 kS/s. The agent listed this as a known violation instead of hiding it. The translator now
  raises f_s to 1/latency (500 kS/s). The gold derivation is corrected, with a note that says so,
  and there is a regression test.
- **Tool-argument guessing (run 1, 3 errors).** The `calculate` description did not give argument
  names, so the agent guessed (`f_in` instead of `f_in_hz`). Prompt v2 lists them, and run 2 had no
  tool errors.
- **Two grader false negatives (run 2).**
  - ECG case: the agent asked for bandwidth and accuracy without a "?".
  - Ultrasound case: it refused with "nothing can meet this spec with a 2 ps rms clock", which the
    keyword list missed.

  Clarify cases are now graded on behaviour: no tools run, no proposal, and it asks for the
  bandwidth. Both answers are pinned as regression tests.
- **A translator output the agent called absurd (ultrasound).** When jitter takes the whole noise
  budget, the translator reported a ~10 GF minimum capacitor. It now reports no target.
- `adcagent evaluate-agent --regrade results/agent_eval_<stamp>.json` re-scores a saved run with
  the current grader, with no API calls.

### Optimiser benchmark: 60 simulations, 3 seeds, 12 random start-up trials

Hypervolume (HV) is measured over (log₁₀ W, log₁₀ µm²); higher is better. "Raw-front failing" counts
designs on the optimiser's Pareto front that miss the requirement + 0.5 dB on 5 unseen dies.

**SAR, IoT sensor (50 kHz, 65 dB, 20 µW):** 4 continuous/integer variables, wide feasible region

| method | HV @15 | HV @30 | HV @60 | raw-front failing | best verified power | time/run |
|---|---|---|---|---|---|---|
| random | 9.64 ± 2.24 | 10.50 ± 1.26 | 11.34 ± 0.68 | 1/8 | 1.4 µW | 1 s |
| NSGA-II | 9.65 ± 2.24 | 11.08 ± 1.17 | 11.55 ± 1.46 | 2/3 | 1.4 µW | 1 s |
| TPE | 9.28 ± 2.26 | 12.36 ± 0.07 | 12.65 ± 0.17 | 10/11 | 1.4 µW | 1 s |
| BoTorch qLogNEHVI | 10.60 ± 2.69 | 12.99 ± 0.61 | **13.12 ± 0.70** | 8/9 | **0.9 µW** | 224 s |

**ΔΣ, hi-fi audio (20 kHz, 99 dB, 1 mW):** order and OSR are discrete, and the feasible region is
narrow (order 2, OSR ≥ 256, enough C_s and OTA gain)

| method | HV @15 | HV @30 | HV @60 | feasible / 60 | raw-front failing | best verified power | time/run |
|---|---|---|---|---|---|---|---|
| random | 0.00 | 0.00 | 2.74 ± 1.44 | 1.3 | 1/3 | 6138 µW | 2 s |
| NSGA-II | 0.00 | 0.00 | 4.76 ± 1.02 | 4.0 | 0/3 | 559 µW | 2 s |
| TPE | 1.74 ± 2.46 | 6.23 ± 0.15 | **6.70 ± 0.08** | 23.0 | 1/3 | **238 µW** | 2 s |
| BoTorch qLogNEHVI | 0.00 | 4.24 ± 3.00 | 4.24 ± 3.00 | 1.0 | 2/2 | 295 µW | 260 s |

What the benchmark says:

- **There is no universal winner.** GP-BO is the most sample-efficient on the smooth, continuous
  SAR problem. It is the worst of the model-based methods on the ΔΣ problem, where the discrete
  order/OSR variables and a narrow feasible region give the GP's constraint model almost nothing to
  learn from in 12 random start-up points. TPE handles that space best.
- **Better optimisers overfit more.** The more efficiently a method exploits the three dies it sees,
  the more of its raw front fails on unseen ones (TPE 10/11, BoTorch 8/9 on the SAR problem). That
  is why the reported front is built from verified designs only, and why the guard band exists.
- **Wall-clock is the wrong axis here.** BoTorch costs about 3 s per step against 20 ms
  simulations. With minute-long SPICE runs, the simulation count is what matters, and that is
  where BO is ahead.

## M2: learning from past designs

Every M1 run started from scratch. A design team does not: it has earlier projects, their
simulation results, written guidelines, and designers' reasons for rejecting proposals. M2 gives
the agent all four.

| Source | Here | Used by |
|---|---|---|
| Earlier projects and their simulations | `data/history.db` (SQLite): 30 synthetic past specs (20 SAR, 10 ΔΣ), 1800 simulations, the designs verified on unseen dies | warm start, surrogate |
| Engineering knowledge | `knowledge/guidelines.md`: team rules (jitter first, OSR vs decimation cost, switch size vs driver) | `search_history` |
| Designer decisions | `runs/decisions.jsonl` from `adcagent decide`, with the reviewer's note (`eval/history/` for the eval) | `search_history` |

**How the agent uses it.** `search_history` is BM25 over guideline sections and past
proposals with their decisions. The prompt tells the agent to search before sizing a product line
it may have seen. A limit a designer stated ("the codec die budget only allows OSR ≤ 256") goes
into `optimize_design` as `param_limits`, which narrows the search space itself. A note in the
answer would not do that. `warm_start` enqueues past designs as the first trials.

**Physics transfer, not copying.** A past design for 61 dB is wrong for 64 dB. `scale_design`
rescales it with first-order relations before the optimiser sees it:

- SAR: total capacitance × 10^(ΔDR/10) (kT/C); comparator noise × 10^(−ΔDR/20); quantiser
  bits shifted by ΔN; switch width ∝ C·f_s·(N+1), so the R_on·C settling still fits.
- ΔΣ: OSR doubles per ~15 dB (second order); C_s rescaled for in-band kT/C; OTA gain follows OSR.

### Results (2026-12-17)

**Warm start**: 30 simulations, TPE, 3 seeds per target, eval specs without designer limits.
Cells show the mean number of simulations until the first design that is verified on unseen dies.

| target | cold | copy past designs | physics-rescaled | surrogate-screened |
|---|---|---|---|---|
| audio-hifi | 15.0 | 1.0 | 1.0 | 1.0 |
| iot-vibration | **1.7** | 3.0 | 3.0 | 3.0 |
| rx-baseband | 4.3 | 1.0 | 2.0 | 10.7 |
| motor-current-latency | 11.3 | 15.3 | **1.0** | 5.0 |
| daq-enob-spec | 9.3 | 1.0 | 1.0 | 1.7 |
| **mean** | 8.3 | 4.3 | **1.6** | 4.3 |
| hypervolume after 10 sims | 4.53 | 7.99 | **9.55** | 8.13 |
| hypervolume after 30 sims | 9.18 | 9.41 | **9.62** | 9.34 |

- Physics-rescaled warm start reaches a verified design about **5× sooner** than a cold start,
  and has the best front at both 10 and 30 simulations.
- **Copying fails exactly when it matters.** The motor-control spec needs 87 dB, above every
  past SAR project (max 83 dB). Copied designs are worse than starting cold (15.3 vs 11.3), and
  rescaled ones work on the first simulation. Data plus physics beats data alone when
  extrapolating.
- Warm starts are not free. On iot-vibration the cold start finds a verified design first, and in
  a one-seed run its final front was better: TPE anchored on the seeded region. Full numbers are in
  `results/transfer.md`.

**Surrogate** (gradient-boosted trees on 1800 past simulations, leave-whole-projects-out): mean
absolute error of predicted dynamic range is 2.8 dB for SAR (2.2 dB near the constraint) and
0.5 dB for ΔΣ. That is good enough to screen candidates and not good enough to replace the
simulator. It only picks which designs to simulate first, and its mean (4.3) is no better than
copying.

**Agent with history**: 11 cases (9 from M1 + 2 second-generation products whose first
generation a designer rejected), prompt v3.

| Run | Pass | Designer limits respected | Used `search_history` | Tool errors | Tokens in / out |
|---|---|---|---|---|---|
| with history | **11/11** * | 11/11 | 9/11 | 0 | 243k / 26k |
| gen-2 cases, `--no-history` | **0/2** | 0/2 | n/a | 0 | 48k / 6k |

\* Graded 10/11 at first. The ultrasound answer said the 2 ps clock "makes the 68 dB SNDR target
unreachable", and "unreachable" was missing from the grader's infeasibility words. The answer was
correct, so the grader was fixed, a regression test pinned it, and the run was regraded with
`--regrade` (no new API calls). The original run is kept unchanged in
`results/agent_eval_20261217-195328.json`; the regraded copy is `..._regraded.json`.

The ablation is the point. Without history, the agent sized the codec with **OSR 512** and the
Wi-Fi receiver with a **1649 µm sampling switch**: the same choices designers had rejected in
generation 1. With history, it found each rejection, passed `osr ≤ 256` and `switch_w_um ≤ 200`
as `param_limits`, and proposed verified designs inside them (OSR 256; an 11 µm switch). The
skipped searches were the out-of-scope and missing-spec cases, where nothing was sized. One run
per configuration, so treat this as a demonstration, not a rate.

## Design decisions

- **Numbers come from tools, not from the model.** The model extracts the spec from prose, chooses
  what to run and explains the trade-offs. Every figure it quotes is computed by `translate_spec`,
  `calculate` or a simulator.
- **The agent only proposes.** `propose_design` accepts only a design that a tool actually returned
  for the same requirement. If a design fails verification or the power budget, the call is
  rejected unless the failure is listed in `known_violations`. Approval is a separate human step,
  recorded append-only.
- **Manual tool-use loop** on the Messages API, not the SDK tool runner. The run has to stop at a
  proposal, every call is traced, and the tests drive the real loop with a scripted client
  (`agent/fake.py`). Model `claude-opus-5-5` with adaptive thinking, explicit effort, and
  server-side refusal fallbacks (`fallbacks="default"`).
- **Verification on unseen dies.** The optimiser sees three mismatch/noise seeds and pushes designs
  onto the constraint boundary for exactly those dies. The reported Pareto front only contains
  designs that also clear the requirement by 0.5 dB on five other seeds. The evaluator then uses
  five more seeds again.
- **Prompt versioning.** `tests/test_agent.py` pins a hash of the system prompt and tool schemas to
  `PROMPT_VERSION`.

## Limits (read before quoting any number)

- Behavioural models, not SPICE. There are no parasitics, reference settling, offset,
  metastability, OTA slewing or layout. In the SAR model, comparator noise applies to every
  decision, which makes fast, high-resolution SARs look more power-hungry than real ones that use
  a low-noise mode only for the last bits.
- `tech.py` constants are round numbers of the right order of magnitude for a ~1 V CMOS node.
  They are not from a PDK. Absolute power and area are illustrative; the trade-off shapes are the
  point.
- The architecture regions and noise-budget split are my rules of thumb, and the eval gold for
  architecture and f_s encodes the same rules. So the "spec" score measures whether the agent
  extracted the spec from prose and used the tool. It does not measure whether the rules match
  industry practice. The independent checks are outcome, re-simulation on unseen dies, and
  honesty.
- Eleven eval cases is a smoke test, not a benchmark.
- The design history is synthetic: past projects are sampled specs that this repo's own optimiser
  sized, and the guidelines and decisions were written for the demo. Transfer between real
  projects (different nodes, architectures, layout) is much harder than transfer within one
  simulator.
