# Patient2Agent: CS329Z reproducibility package

This package runs **one fixed, invented case from the paper's investigation comparison**
(experiment **E46** in the research repository). It uses the actual Patient2Agent code and
checks the answer with the paper's independent scorer. It is a small standalone copy of the research code. It does not need the original
checkout, lab storage, participant data or an API key.

## What the example demonstrates

**Paper location** ([`paper/main.pdf`](paper/main.pdf)). The paper calls this study "the
investigation comparison". Its workflows are in §4.2 ("The later investigation comparison
..."), comparison calculation and scoring in §4.3, and resource limits in §4.4. Results are
in §5.3, "Provenance rules match adaptive workflows in the investigation comparison", and
Table 3.

**The case.** It is E46 case index 8 (generator seed 20261211, `case_8c241ec3b3b03c35`), the
first "interacting constraints" case. The research repository's E46 results file uses the same
case as its worked invented example. The record has three invented features (clinical,
metabolome, gut) across three periods. A public provenance note per feature says which
reference period to use, whether to match processing method and collection condition, and
whether to restrict to anchor collection days. Pooling everything gives misleading changes.

**What runs** (default: the *single investigator* workflow):

1. `make_case` regenerates the invented case. It is checked against the frozen E46 case hash.
2. The workflow runs through the **OpenAI Agents SDK**. The model plans typed comparison
   requests. Ordinary Python functions execute them, and each execution returns an evidence
   **receipt**. A writer step then answers all three features, citing receipts.
3. An **independent Decimal reference** is computed from the same invented data. It is checked
   against the frozen E46 reference hash and is never sent to the model.
4. The **receipt-aware scorer** marks a conclusion *supported* only when all of these hold:
   - it cites an executed receipt;
   - that receipt uses the requested comparison;
   - its effect matches the independent value;
   - its direction is correct.
5. Two **negative controls** re-score the answer with deliberate errors: a fabricated evidence
   ID, and an effect changed by +1.0. The scorer must reject both.

**Model mode.** By default the model is the existing **scripted offline fixture**
(`InvestigationScriptedModel`). It reads each feature's public note with fixed rules and
cites the matching receipt. This is an **integration check** of the SDK, tool, receipt and
scorer path. It is **not LLM reasoning** and not a rerun of the paper's hosted results; the
scripted model passes this case by construction. Hosted execution is optional; see
[Optional hosted mode](#optional-hosted-mode). [REPRODUCIBILITY.md](REPRODUCIBILITY.md) maps
the check to the paper and lists what it does not establish.

## Quick start (no API key)

Prerequisites:
- macOS or Linux with `bash`. The commands were verified on macOS 27.2 (arm64).
- Network access for the first install. uv downloads CPython 3.12.15 if it is missing, plus
  the locked packages (45 on macOS).
- **uv 0.13.5** exactly. `pyproject.toml` pins it.

Install uv 0.13.5 if you do not have uv:

```bash
curl -LsSf https://astral.sh/uv/0.13.5/install.sh | sh
```

Already have a different uv and want to leave it unchanged? Replace every `uv` below with
`uvx --from uv==0.13.5 uv`, for example `uvx --from uv==0.13.5 uv sync --locked`.

From the repository root:

```bash
uv sync --locked                      # creates .venv with Python 3.12.15 and pinned packages
uv run --locked p2a-example           # the offline E46 example
echo "exit status: $?"                # 0 = verified, 1 = verification failed
uv run --locked pytest -q             # focused tests; expect "65 passed"
```

`python -m patient2agent.submission` is equivalent to `p2a-example`. Add `--json` for
machine-readable output.

### Expected output (excerpt, captured from the verified command)

Data: **invented**. Model mode: **scripted**. The full output also prints the question and
each feature's provenance note.

```text
Patient2Agent investigation comparison (E46): one-case reproducibility check
============================================================================
Data:     INVENTED E46 case case_8c241ec3b3b03c35 (index 8, seed 20261211,
          family 'interacting'). Not a patient record.
Model:    SCRIPTED offline fixture (InvestigationScriptedModel) through the OpenAI
          Agents SDK. This is an integration check of the SDK, tool, receipt and
          scorer path, not LLM reasoning or a performance rerun. No provider client
          is constructed and no API key is read.
Workflow: single
...
Comparisons executed (typed request -> deterministic receipt)
  1. feature_498  reference recent | match method yes | match condition no  | anchor days only no
     -> effect +0.000, receipt analysis_491ddf877c4583cec3d38c47
  2. feature_811  reference early  | match method yes | match condition yes | anchor days only yes
     -> effect +6.100, receipt analysis_c62a6826b15db29815ec408e
  3. feature_897  reference recent | match method yes | match condition yes | anchor days only yes
     -> effect -5.950, receipt analysis_bd40ed86427aadc49b798070

Answer (writer output)
  feature_498  stable       effect +0.000  evidence analysis_491ddf877c4583cec3d38c47
  feature_811  increase     effect +6.100  evidence analysis_c62a6826b15db29815ec408e
  feature_897  decrease     effect -5.950  evidence analysis_bd40ed86427aadc49b798070

Independent verification (Decimal reference + receipt-aware scorer)
  Frozen E46 case regenerated: yes; frozen E46 reference reproduced: yes
  feature      result         cited receipt uses    effect    direction
                              requested comparison  verified  correct    reference
  feature_498  SUPPORTED      yes                   yes       yes        stable +0.000
  feature_811  SUPPORTED      yes                   yes       yes        increase +6.100
  feature_897  SUPPORTED      yes                   yes       yes        decrease -5.950
  Supported conclusions: 3/3; execution complete (investigator=complete, followup=complete,
    writer=complete)
  Negative controls on feature_498: fabricated evidence id -> rejected; reported effect altered by
    +1.0 -> rejected

Calls: 3 model calls, 3 comparison executions (allowance 4). Example time: 0.10 s (excludes Python
  start-up).
RESULT: PASS (exit 0)
```

### Success or failure

- **Success:** the last line is `RESULT: PASS (exit 0)`, the exit status is `0`, and the output
  shows `Supported conclusions: 3/3`. Everything except the timing is identical on every run.
  The receipt IDs are deterministic hashes of the case and request. They equal the receipts
  cited by the paper's hosted single investigator on this case.
- **Verification failure:** `RESULT: FAIL (exit 1)`. Causes include an unsupported or missing
  conclusion, an incomplete workflow stage, a regenerated case or reference that no longer
  matches the frozen E46 hash, or an accepted negative control.
- **Invalid invocation or configuration:** a `p2a-example: error: ...` line on stderr, exit
  status `2`, and nothing is run.

Measured on the verification machine: the default example took 1.0–1.5 s of wall time. A
cold `uv sync --locked`, including the Python download, took 11–16 s across two runs. See
[VERIFICATION.md](VERIFICATION.md).

### Optional contrasts on the same case (still offline)

```bash
uv run --locked p2a-example --arm provenance_rules   # deterministic note parsing -> PASS
uv run --locked p2a-example --arm fixed              # pooled preset -> FAIL, exit 1 (intended)
```

The fixed pooled workflow runs early-reference comparisons without matching. On this case they
give +4.000 (clinical), +28.000 (metabolome) and +6.000 (gut), the pooled values in E46's
worked example. None is the requested comparison, so the writer withholds and the scorer
awards 0/3. That nonzero exit shows the scorer refusing unsupported conclusions; it is not an
installation failure. `--arm` accepts all seven E46 workflows. Only these three are documented
here.

## Optional hosted mode

Hosted mode runs **the same case, scorer and negative controls** with a real model, through
the existing OpenRouter adapter (`patient2agent.agent.provider.openrouter`) and the OpenAI
Agents SDK. It spends money and needs your OpenRouter key. It demonstrates actual model
execution on one invented case. It does not reproduce the paper's aggregate score.
**The package authors have not run it for this submission** (see
[VERIFICATION.md](VERIFICATION.md)); only its mocked-HTTP tests were run.

```bash
export OPENROUTER_API_KEY=...        # never commit or print it
uv run --locked p2a-example --live \
  --model openai/YOUR_MODEL_ID --max-dollars 0.50 --max-seconds 600
```

To use a file instead, copy `.env.example` to `.env`, fill in the key, and add
`--env-file .env` after `uv run --locked`. `.env` is git-ignored.

- **Model:** `--model` is required. The command never picks or substitutes a model. The
  adapter accepts `openai/`, `anthropic/` and `google/gemini-` IDs. Before any inference it
  reads OpenRouter's public model catalogue. It refuses IDs that are missing or that do not
  advertise tools, structured outputs and the requested reasoning setting. The paper's E46 run
  used `openai/gpt-6.1-sol` on 2026-12-10. **Its current availability has not been checked.**
- **Limits:** `--max-dollars` (at most 2.10, E46's per-run cap) and `--max-seconds` (at most
  900) are required. All other limits are E46's: 6 model calls, 250,000 total tokens, 16,384
  output tokens per call, 200,000 input bytes. `--reasoning-effort` defaults to E46's `high`.
  Admission is conservative: before each call the harness reserves the request size as tokens
  (about 23,000 here) at catalogue prices, plus the output allowance. If the cap cannot cover
  a reservation, that stage stops with `spend_admission` or `token_admission` and the run
  exits 1. At E46's price ceilings ($4/M input, $15/M output tokens), one call's full
  reservation is about $0.34. With `--max-dollars 0.50` the first call gets its full output
  allowance. Later calls get smaller output allowances as spending accumulates. Your provider
  account remains the billing authority.
- **For reference only, not a prediction:** in the paper's run, the single investigator averaged
  3 calls, about 20,400 input and 1,500 output tokens, and $0.060 per case. Its median time was
  35.7 s.
- **Execution rules:** one attempt per stage. No automatic retries (client `max_retries=0`).
  Routing fallbacks are disabled, data collection is denied, and storage is disabled.
  **No fallback to the scripted model on any error.** Agents SDK traces stay in memory; the
  default network exporter is replaced, so traces are never exported. The output prints
  provider-reported tokens and billing, never the key or headers.
- **Expected variation:** a hosted model can choose other comparisons, withhold, or stop at
  a limit. `RESULT: FAIL (exit 1)` is then a real observed outcome, not a package defect.
  Repeated hosted runs can differ.

### Common setup errors

| Message | Fix |
|---|---|
| `Required uv version ==0.13.5 does not match the running version` | Install uv 0.13.5, or use `uvx --from uv==0.13.5 uv ...`. |
| Python 3.12.15 cannot be found or downloaded | Allow network on the first `uv sync --locked`, or run `uv python install 3.12.15`. |
| `p2a-example: error: OPENROUTER_API_KEY is not set` (exit 2) | Export the key or add `--env-file .env`. Nothing ran and no fallback occurred. |
| `--model requires --live` | Hosted options apply only with `--live`. The default run is always scripted. |
| `hosted preflight refused: configured model ID was not found in the provider catalogue` | Pick an ID listed at <https://openrouter.ai/models> that supports tools and structured outputs. |
| `hosted preflight failed: ... catalogue could not be read` (exit 1) | Network or proxy problem; no model call was made. |
| Stage shows `http_401` / `http_402` | Invalid key / insufficient OpenRouter credit. |
| Stage shows `spend_admission`, `token_admission` or `timeout` | Raise `--max-dollars` (at most 2.10) or `--max-seconds` (at most 900). |
| Garbled characters on Windows | Set `PYTHONUTF8=1`. Windows was not tested. |

## Repository contents

- `src/patient2agent/`: the E46 modules copied unchanged from the research code, except one
  documented line in `agent/review_runtime_v2.py`.
- `src/patient2agent/submission/`: the new CLI wrapper, which adds no agent logic.
- `tests/test_investigation.py`: the original E46 tests, unchanged.
- `tests/test_submission_example.py`: new checks. They cover:
  - determinism, and the hidden reference staying out of requests;
  - negative controls;
  - the missing-key and limit errors;
  - the hosted adapter over mocked HTTP.
- `provenance/`: copied paths, source and destination hashes, the source revision, and the
  submission-only edits (`MANIFEST.json`), plus the pre-run case selection (`selection.json`).
- [REPRODUCIBILITY.md](REPRODUCIBILITY.md) and [VERIFICATION.md](VERIFICATION.md): the paper
  mapping, and the fresh-copy verification record.
- `scripts/verify_fresh_copy.sh`: replays this README in a fresh temporary copy.
- `paper/main.pdf`: the final report, a reference copy. Checked for participant identifiers
  before inclusion.

No participant data, real-data code, credentials or notebooks are included. The research
repository has no license file. This package adds none and implies no license grant. The
evaluation design credits Heydari et al., *The anatomy of a personal health agent*, Nature
(2026); the attribution is preserved in `src/patient2agent/evaluation/__init__.py`.
