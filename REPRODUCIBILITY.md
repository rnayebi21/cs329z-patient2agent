# Reproducibility scope

## Example to paper mapping

| Item | This package | Paper / research repository |
|---|---|---|
| Study | Research ID E46, provenance-aware adaptive investigation | The paper's "investigation comparison": §4.2–4.4, §5.3, Table 3 of `paper/main.pdf` |
| Data | One invented case: index 8 of 16, seed 20261211, `case_8c241ec3b3b03c35`, family *interacting* | 16 invented cases in 4 families. The research repository's E46 `RESULTS.md` uses this case as its worked example |
| Case generator | `synthetic.investigation.make_case`, copied unchanged | Same function. The frozen E46 case hash is re-checked on every run |
| Workflow | `agent.investigation.run_investigation`, default arm `single` | Seven E46 workflows, one attempt per case and workflow |
| Tools / evidence | `tools.investigation`: typed comparisons issue receipts | Same |
| Reference / scorer | `evaluation.investigation.freeze_reference` and `score` | Same. The frozen E46 reference hash is re-checked on every run |
| Model | Default: the scripted `InvestigationScriptedModel`. Optional: an explicitly named OpenRouter model | Hosted `openai/gpt-6.1-sol` with high reasoning effort (2026-12-10) |
| Endpoint | Supported conclusions out of 3 for this case | Supported conclusions out of 48 per workflow |

The case was selected and recorded in `provenance/selection.json` before the example was
first run.

## What the default check establishes

- The copied code installs and runs standalone. It uses the pinned Python, the locked
  dependencies and the real OpenAI Agents SDK runner, with no research checkout or data.
- The generator regenerates the frozen E46 case exactly. The independent Decimal
  implementation reproduces the frozen E46 reference for it. Both are checked by
  canonical SHA-256.
- Model-selected typed requests go through the bounded workflow and execute as deterministic
  comparisons. Each comparison issues a receipt.
- The writer's answer is scored only against executed receipts. The scorer awards credit only
  when four conditions hold:
  - the cited receipt exists;
  - the receipt uses the requested comparison;
  - the effect matches the independent value;
  - the direction is correct.
- The two negative controls are rejected by that scorer: a fabricated evidence ID, and an
  effect altered by +1.0.
- On the same case, the pooled preset (`--arm fixed`) is not credited. Its comparisons
  reproduce the pooled values in E46's worked example: +4.000, +28.000 and +6.000.
- The default path makes no model API or telemetry calls. A process-level socket block and
  the pytest network guard both confirm this; see VERIFICATION.md. The hidden reference never
  appears in any model request; tests confirm this.

## What the scripted model does

`InvestigationScriptedModel` is the research repository's own SDK fixture, copied unchanged
from `agent/investigation_offline.py`. It is not a language model and does no inference. On a
planning call, it parses each feature's public provenance note for fixed phrases, using the
same rules as the provenance-rules control. It then requests any matching comparison not yet
executed. On the writer call, it copies the effect of the matching receipt and applies the
±2.0 direction threshold, or withholds if no receipt matches. Its token counters are fixed
placeholders, 100 input and 50 output tokens per call at $0. They are not measured usage, so
the example does not print them.

The scripted model therefore passes this case by construction. A pass shows that the SDK,
tool, receipt and scorer path is wired correctly. It does **not** show that a language model
can select the right comparisons.

## Relation to the paper's results

The paper's E46 numbers come from hosted inference over all 16 cases and 7 workflows. The
saved hosted outcomes for **this case** are in the research repository's
`experiments/e46_adaptive_investigation/synthetic-candidate-records.json`, which is not
redistributed here:

| Workflow | Supported (hosted E46, this case) |
|---|---:|
| Fixed pooling | 0/3 |
| Inventory heuristic | 2/3 |
| Provenance rules, single investigator, self-review, MAS, exhaustive fixed | 3/3 each |

The hosted single investigator cited the same three receipts that the scripted run prints,
because receipts are deterministic hashes of the case and request. The table is quoted from
saved results for context. This package does not recompute it.

## What would require more than this package

| Requires | What |
|---|---|
| An OpenRouter key, a model ID and a spending cap | `--live` on this case. This is real model execution, with run-to-run variation. Not run for this submission |
| An API key plus the full research checkout and a new declared attempt | Rerunning the paper's 112-slot E46 comparison or its aggregate scores. Not included |
| Private or approved data | The paper's real-data studies: public iPOP development records (E30/E35) and the separately authorized single-participant export (E42–E45). No real data, real-data code or participant outputs are included |
| Independent clinical review | Any clinical meaning. E46 features, units and thresholds are invented. Scores measure exact comparison selection and grounding, not clinical accuracy, narrative quality or usefulness |

Invented-data results here are not a substitute for the paper's real-data findings. They are
not evidence of clinical accuracy.
