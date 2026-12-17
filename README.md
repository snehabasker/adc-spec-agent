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

## Quick start

```bash
uv venv .venv && uv pip install -e ".[bo,dev]"      # Python 3.11+
adcagent translate --case audio-hifi                 # spec -> requirements + derivation
adcagent optimize --case iot-vibration --method nsga2 --budget 60
adcagent benchmark --case iot-vibration --budget 60 --seeds 3
adcagent evaluate-agent --check-only                 # offline: cases valid, scripted run graded
# needs Claude credentials (ANTHROPIC_API_KEY):
adcagent ask "Battery vibration sensor: 50 kHz band, 62 dB SNDR, under 20 uW"
adcagent proposals
adcagent decide <run-id>/prop-1 approve --by <name> --note "ok for tape-in review"
adcagent evaluate-agent                              # live: 9 cases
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
- Nine eval cases is a smoke test, not a benchmark.
