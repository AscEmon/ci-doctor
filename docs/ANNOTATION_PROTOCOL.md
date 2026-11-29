# Annotation Protocol

How the labels behind CI Doctor's evaluation are checked for reliability: a second human
annotator, optional LLM annotators, and the agreement report. It complements
[LABELING_GUIDELINE.md](LABELING_GUIDELINE.md), which defines *how* to label one job;
this document defines *who* labels, *what they may see*, and *what is reported*.

---

## 1. Purpose

The analyzer is scored against human labels (`data/labels.jsonl`). Those scores are only
as good as the labels, so we measure how reproducible the labels are:

- **Inter-annotator agreement** between the main human labeler and a second human on a
  fixed random sample.
- **LLM annotators** as an additional, cheap point of comparison: how close a model that
  follows the same guideline gets to the humans, how often it skips, how consistent it is
  with itself, and whether its stated confidence means anything.

LLM annotation is a **measurement tool**. It is separate from the analyzer (the system
under test), uses its own prompt and schema, and its labels are never used as ground
truth (section 6).

## 2. Annotators and files

| Annotator | Command | Output |
|---|---|---|
| Main human | `cidoc label` | `data/labels.jsonl` (ground truth) |
| Second human | `cidoc label --annotator <name> --sample N --split test2 --seed S` | `data/labels_<name>.jsonl` and the frozen sample `data/sample_<name>.json` |
| LLM annotator | `cidoc annotate-llm --provider oai\|gemini --model <m> --split test2 (--manifest <file> \| --all)` | `data/labels_llm-<provider>-<model>.jsonl` |

`data/` is never committed. Every record in an annotator file carries the `annotator`
name; LLM records also carry `prompt_version`, `repeat`, `rule`, `model_family` and
`prompt_tokens` (as reported by the server); second
human records carry `seconds` (time from showing the job to the answer). `labels.jsonl`
also holds the main labeler's skip records (annotator `main`, see section 7); the
annotator name `main` is reserved.

## 3. Independence rule

An LLM annotator must come from a **different model family** than the analyzer (currently
Gemini, `CIDOC_MODEL`). A model judging failures like the one being scored shares its
blind spots, which inflates agreement.

The tool enforces and records this:

- The analyzer's exact model is **refused** (with any provider, including a Gemini model
  behind an OpenAI-compatible endpoint) unless `--allow-same-model` is given.
- Any other model of the analyzer's family runs with an **independence warning**.
- Each LLM label stores `model_family` (from the model name: gemini, gemma, openai,
  claude, llama, qwen, mistral, deepseek, phi, or unknown). Report it with every LLM
  result, and report same-family runs separately, marked as such.

The second human labels without consulting the main labeler, and the two never discuss
individual jobs until agreement has been computed.

## 4. Blindness

Every annotator decides from the job and the guideline only.

| Shown | Main human | Second human | LLM annotator |
|---|---|---|---|
| Job header: repo, workflow, event and branch, runner, failed steps, job URL | yes | yes | yes (the same rows, from one shared function) |
| Log: failed-step focus view with stored line numbers (full view as fallback) | yes | yes | yes (first view only, within a token budget; earliest lines dropped first) |
| Rule-based hint | yes | **no** | **no** |
| Another annotator's label or root cause | no | **no** | **no** |
| Analyzer prediction | no | **no** | **no** |
| Fix commit (`fix_sha`) | may check it (guideline section 7) | no | **no**, except the `--with-fix` ablation |

- The second human's session shows neither the first label nor the hint; a test checks
  that the first root cause never appears on screen.
- The LLM prompt is built from a job record that has no label, hint, prediction or
  `fix_sha` field, so none can leak in. Log text is untrusted data inside `<ci_log>` tags.
- `--with-fix` adds only the fix commit's changed file names and sizes. It exists for one
  ablation (does knowing the fix change the label?) and its results are reported
  separately, never pooled with blind runs.

## 5. Freeze before test

Test splits are labeled and annotated once, with everything fixed in advance.

1. **Pilot on `dev` only.** Try prompts, models and budgets on `dev`; never on `test1`
   or `test2`.
2. **Freeze the guideline and the annotator prompt** before any test-split run. The
   annotator prompt version is a hash of the rules, the full guideline, the templates,
   the job header layout, the schema and the options (token budget, `--with-fix`), so any
   change produces a new version. Record it.
3. **Freeze the sample.** The second human's first run writes `data/sample_<name>.json`
   (job ids, split, seed, N, hash of `labels.jsonl`). Later runs use exactly those jobs;
   different `--split`, `--sample` or `--seed` is refused. LLM annotators use the same
   jobs with `--manifest data/sample_<name>.json`.
4. **Freeze the labels.** `cidoc label freeze --split test2` writes
   `docs/frozen/test2_<date>.json` (job ids, categories, evidence lines, confidence and a
   hash of each full record; no log text or root causes), which is committed. `cidoc
   label edit` then refuses those labels; `--unfreeze --reason "<why>"` overrides and
   appends the change to `docs/frozen/changes.log` (root causes as hashes). Labels added
   later are frozen by another `label freeze`. `cidoc label verify-frozen` must pass
   before results are reported.
5. **One experiment per file.** An LLM output file holding labels from another prompt
   version is refused; start a new file for a new version.
6. **No tuning on test results.** After a test-split run, the guideline and prompt are
   not changed to improve that split's agreement. A changed version is a new experiment
   on a new sample.

## 6. LLM labels are never ground truth

- LLM annotators write only `labels_llm-*.jsonl`. Every write is checked first and is
  refused if the target is `labels.jsonl` by name, by resolved path, or by symlink or hard
  link to it.
- Eval reads only the labels in `data/labels.jsonl` (skip records are not labels). LLM
  labels are never merged into it, never used to fill gaps, and never used to decide a
  disputed human label.
- When a human label is re-checked (dev only, per the guideline), it is decided from the
  log and the guideline, not from any annotator's answer.

## 7. Skips

A skip means "the log does not show why the step failed". It is an answer, not an error.

| Annotator | What a skip writes |
|---|---|
| Main human (`cidoc label`) | A record with category `skip` and annotator `main` (job id, seconds, split; no cause, evidence or confidence). The job is not offered again. `cidoc label edit <job>` turns a skip into a label, and s (after a y/n confirmation) turns a label into a skip. |
| Second human (`--annotator`) | A record with category `skip` (job id, annotator, seconds, split; no cause, evidence or confidence). Resume moves past it. |
| LLM annotator | A label with category `skip` (evidence may be empty). |

In the agreement report:

- **Skip rate** per annotator: skips over the jobs it answered.
- **Pairwise kappa:** jobs that either side skipped are excluded from that pair's kappa
  and counted separately ("skipped by either").
- **Calibration:** skipped jobs are excluded.
- **Self-consistency:** `skip` counts as an answer, so a model that skips on every repeat
  is consistent.
- **Eval:** `skip` is not a taxonomy category; eval never scores it.

Main labeler skips are recorded from the commit "feat(labels): record main labeler
skips" on. Earlier skips were not recorded: those jobs have no record, were offered again
in later sessions, and do not count in the main file's skip rate. Report the main
labeler's skip rate as covering only jobs seen after that change.

## 8. Procedure

```bash
# 1. Second human: fixed random sample of test2 labels, blind (resumable).
cidoc label --annotator <name> --sample 30 --split test2 --seed 42

# 2. LLM annotator on the same jobs: estimate first, then run.
cidoc annotate-llm --provider oai --model <model> --split test2 \
    --manifest data/sample_<name>.json --repeats 3 --dry-run
cidoc annotate-llm --provider oai --model <model> --split test2 \
    --manifest data/sample_<name>.json --repeats 3 --max-cost 1.00

# 3. Agreement across everyone.
cidoc agreement --files data/labels.jsonl data/labels_<name>.jsonl \
    data/labels_llm-oai-<model>.jsonl

# Two humans in detail (per-category agreement, confusion matrix).
cidoc agreement --b data/labels_<name>.jsonl
```

Notes:

- Repeats use temperature 0 unless the provider ignores it; repeat 0 is the primary label
  used in all pairwise numbers.
- Answers are cached; reruns are free. An answer that failed validation is cached too and
  is asked again only with `--retry-invalid`.
- A server that cuts prompts to fit a small context window is caught two ways: an answer
  whose reported `prompt_tokens` is far below our estimate is rejected, and a run stops
  once 3 calls with prompts of different sizes report the same `prompt_tokens` ("server
  context window is capped at ~N tokens"). Answers from such a server are all suspect;
  purge the run, restart the server with a larger context window, and run again.
- A run that cannot be trusted (for example one made with a too-small server context
  window) is discarded with `cidoc annotate-llm --provider <p> --model <m> --purge`: it
  deletes that annotator's output file and its cached answers for every prompt version,
  after listing them and asking (`--yes` skips the question). It never touches
  `labels.jsonl` or other annotators' files.
- A local OpenAI-compatible server (for example Ollama at `http://localhost:11434/v1`)
  keeps log excerpts on the machine.

## 9. Reporting

Report every number with its `n`. Kappa on small samples is unstable; do not round away
the sample size.

**Table A: annotators.** Name, kind (human / LLM), model and `model_family`, prompt
version (LLM; printed at the start of each run and stored on every label, and it covers
the guideline text), jobs answered, skips, skip rate. Mark same-family and
`--with-fix` runs.

**Table B: pairwise agreement.** For each pair: jobs both answered, skipped by either,
jobs compared, raw agreement, Cohen's kappa. The `cidoc agreement --files` matrix gives
all pairs at once.

**Table C: human-human detail.** Per-category specific agreement (2·both / (A + B)) and
the A × B confusion matrix from the two-file report, with the disagreements discussed
qualitatively (which guideline boundary caused each).

**Table D: LLM self-consistency** (runs with `--repeats` ≥ 2). Repeats, jobs with all
repeats present, share where all repeats agree, Fleiss' kappa across repeats.

**Table E: confidence calibration.** For each annotator, agreement with the main human
file at stated confidence 1, 2 and 3 (with `n` per level). Higher confidence should mean
higher agreement.

Also state: sample size and seed, split, guideline version, the annotator prompt version,
providers and models, whether endpoints were local or hosted, and that the main
labeler's skips are recorded only from the change described in section 7.

## 10. Data handling

- Logs are redacted when mined; the annotator sends only the redacted focus-view excerpt
  and the job header. With a hosted endpoint, check its data-retention terms before use;
  prefer a local model where possible.
- API keys come from the environment (`GEMINI_API_KEY`, `CIDOC_OAI_API_KEY`) as secrets,
  are never logged, and are never sent over plain `http` to a host other than this
  machine.
- `data/` (labels, logs, caches, manifests) is never committed.
