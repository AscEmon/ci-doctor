# CI Doctor for Mobile

[![CI](https://github.com/AscEmon/ci-doctor/actions/workflows/ci.yml/badge.svg)](https://github.com/AscEmon/ci-doctor/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)

**An LLM-based tool that diagnoses failed CI builds in Flutter, Android and iOS projects, evaluated
on a human-labeled dataset of real GitHub Actions failures.**

> Status: research prototype. Data collection, the LLM analyzer, the tool-using agent, a
> stronger-model comparison and an annotation reliability study are complete. A paper draft and
> dataset release are in progress.

---

## Why this project

- CI builds fail often, and finding the real cause in a long log takes developer time.
- Mobile CI adds its own failure modes: Gradle and AGP, Xcode and CocoaPods, code signing, app
  store uploads, and many interacting tool versions.
- Existing AI tools for CI failures are general-purpose and are not evaluated on mobile projects.
- There is no public, human-labeled dataset of mobile CI failures to measure such tools against.

CI Doctor addresses this with a mobile-focused diagnosis tool, a labeled dataset, and an
evaluation protocol with frozen prompts, frozen labels and a held-out test set.

## Results

All numbers are on the **held-out test set (test2, n = 150)**. The labeling guideline and the
analyzer prompt were frozen before test2 was labeled, and test2 labels were frozen (hash committed
in `docs/frozen/`) before any model was run on them.

### Diagnosis accuracy

| Method                                       | Accuracy  | Evidence-line hit rate | Input tokens / item |
| -------------------------------------------- | --------- | ---------------------- | ------------------- |
| Regex baseline (no LLM)                      | 31.3%     | 28.0%                  | 0                   |
| **LLM, log only** (Gemini 3.5 Flash-Lite)    | **74.7%** | **86.7%**              | ~5.4K               |
| LLM agent, same prompt, no tools             | 72.7%     | 86.0%                  | ~6.9K               |
| LLM agent with read-only tools               | 72.0%     | 86.0%                  | ~13.0K              |
| Larger model, log only (Claude Opus 5.5)     | 71.3%     | 87.3%                  | ~8.4K               |

Margin of error at n = 150 is about ±7 points. Flash-Lite and Opus differ on 23 items (14 vs 9),
which is not a significant difference (McNemar, p ≈ 0.40).

### Label reliability (same 50-job test2 sample)

| Comparison                                                  | Items | Agreement | Cohen's κ |
| ----------------------------------------------------------- | ----- | --------- | --------- |
| Main annotator vs second annotator                          | 45    | 57.8%     | 0.52      |
| Main annotator vs LLM annotator (Qwen 2.5 14B)              | 50    | 60.0%     | 0.54      |
| Main annotator vs LLM annotator (Qwen 2.5 7B)               | 49    | 36.7%     | 0.30      |
| Analyzer (Flash-Lite) on the 26 items both humans agreed on | 26    | 92.3%     | —         |
| Analyzer (Opus) on the same 26 items                        | 26    | 92.3%     | —         |
| Analyzer (Flash-Lite) on adjudicated labels                 | 48    | 81.2%     | —         |

The two annotators labeled independently; disagreements were then resolved jointly using the
guideline, without seeing any model output (17 resolved to the main annotator's label, 4 to the
second annotator's, 1 new label, 2 skipped).

### Main findings

1. **LLMs far outperform rules.** 74.7% vs 31.3% on 150 unseen failures. The regex baseline almost
   never recognizes environment causes (registry rate limits, tool-version changes); the LLM does.
2. **The model finds the error; naming it is harder.** It points to the right log lines 86.7% of the
   time. Most mistakes are about the category, not about locating the error.
3. **On clear cases the model is near-perfect.** Where two humans independently agreed, both
   models were right 92.3% of the time. Remaining errors concentrate on items where humans also
   disagree (`ci_config`, `toolchain_version`, `other`).
4. **A much larger model did not help.** Claude Opus 5.5 scored 71.3% vs 74.7% for Flash-Lite (not
   significant). The two models agreed with each other on 79% of items, more than the two humans
   (58%).
5. **Tools did not help a small model.** Read-only tools gave no accuracy gain at 2.4× the input
   tokens; prompt and tool effects were separated with a no-tools ablation.
6. **Tuning inflates scores.** Accuracy on the tuned dev set (87.7%) was 13 points higher than on
   the held-out test set.
7. **About a third of failures come from the CI setup or environment**, not the app's code.

## Method in brief

1. **Mining:** discover popular open-source Flutter projects, download logs of failed GitHub
   Actions jobs (last 90 days), and pair each failure with the next successful run (fix commit).
2. **Cleaning:** remove framework repos, bots, fork PRs, PR-hygiene and aggregator jobs; redact
   secrets with an audited, low-false-positive rule.
3. **Labeling:** a human labels each failure with a category, a one-line root cause, evidence lines
   and a confidence, following the [labeling guideline](docs/LABELING_GUIDELINE.md) (ordered
   decision procedure, 14 categories including mobile-specific `store_release` and `ci_config`).
4. **Splits and integrity:** `dev` (57) for prompt development, `test1` (25, older guideline),
   `test2` (150, main result). Test labels are frozen; any later correction is logged with a reason.
5. **Analyzer:** deterministic log preprocessing, structured JSON output, a prompt-injection-aware
   system instruction, response cache, cost guard.
6. **Agent:** read-only tools bound to the failing commit (repo files, workflow, full-log search,
   sibling jobs, previous run, commit changes). The later fix commit is never shown to the model.
7. **Reliability:** a blind second annotator, two LLM annotators from a different model family, and
   a joint adjudication session ([annotation protocol](docs/ANNOTATION_PROTOCOL.md)).

### Secret redaction

Logs are redacted before they touch disk (`src/cidoc/redact.py`); each stored log records the
`REDACTOR_VERSION` it was redacted with. Vendor rules mask known token formats (GitHub, AWS,
`sk-`, JWT, private-key blocks, and Supabase `sb_publishable_` / `sb_secret_` keys).
`assignment_secret` masks random-looking values assigned to a secret-sounding name.
`env_key_assignment` masks the value (never the name) of an UPPER_SNAKE env var ending in `_KEY`,
`_SECRET`, `_TOKEN` or `_PASSWORD`, e.g. `POCKETBASE_ENCRYPTION_KEY=[REDACTED:env_key_assignment]`,
when it has 16+ characters and no spaces. It skips lowercase names (actions/cache `key:`,
`restore-keys:`), `*CACHE*_KEY` names, file paths and `$VAR` references.

When the rules change, re-redact stored logs offline (no refetch):

```sh
uv run cidoc mine reredact           # dry run: new masks per rule and masked example lines
uv run cidoc mine reredact --apply   # rewrite the logs and update the DB rows
```

Line numbers never change, since labels cite them as evidence: a log whose line count would change
is left untouched and reported as an error.

## Repository layout

| Path                          | Contents                                                                            |
| ----------------------------- | ----------------------------------------------------------------------------------- |
| `src/cidoc/miner/`            | Repo discovery, failed-run mining, fix pairing, filters, redaction audit            |
| `src/cidoc/labeling/`         | Labeling tool, hints, freezing, blind second annotator, agreement, adjudication     |
| `src/cidoc/analyze/`          | Log preprocessing, prompt, output schema, cache, cost guard                         |
| `src/cidoc/llm/`              | Providers (Gemini, OpenAI-compatible/Ollama, Claude Code CLI), rate limits, retries |
| `src/cidoc/agent/`            | Agent tools, loop, trajectory recording, tool cache                                 |
| `src/cidoc/annotator/`        | LLM annotator (strict rules + full guideline); never writes ground truth            |
| `src/cidoc/eval/`             | Regex baseline, metrics, eval runner, run comparison                                |
| `docs/LABELING_GUIDELINE.md`  | Labeling rulebook and category definitions                                          |
| `docs/ANNOTATION_PROTOCOL.md` | Rules for the second annotator, LLM annotators and adjudication                     |
| `docs/frozen/`                | Hashes of frozen test labels and the change log                                     |
| `tests/`                      | ~1,190 tests; none use the network                                                  |

## Quick start

```sh
brew install uv            # or see https://docs.astral.sh/uv/
uv sync
cp .env.example .env       # set GITHUB_TOKEN (read-only) and GEMINI_API_KEY
uv run cidoc --help
```

Check the code without data or API keys:

```sh
uv run pytest
uv run ruff check .
uv run mypy
```

Reproduce the experiments (requires tokens; `data/` is local and gitignored):

```sh
# data and labels
uv run cidoc mine discover && uv run cidoc mine runs
uv run cidoc mine reredact --apply   # after a redactor rule change
uv run cidoc label

# diagnosis on the held-out test set
uv run cidoc eval --model regex-baseline --split test2
uv run cidoc eval --model gemini-3.5-flash-lite --split test2
uv run cidoc eval --model gemini-3.5-flash-lite --agent --split test2
uv run cidoc eval --model claude-cli:claude-opus-5-5 --split test2   # via the local Claude Code CLI

# reliability
uv run cidoc label --annotator <name> --sample 50 --split test2 --seed 42
uv run cidoc annotate-llm --provider oai --model qwen2.5:14b --split test2 --manifest data/sample_<name>.json
uv run cidoc agreement --files data/labels.jsonl data/labels_<name>.jsonl --manifest data/sample_<name>.json
uv run cidoc adjudicate --a data/labels.jsonl --b data/labels_<name>.jsonl --manifest data/sample_<name>.json
```

Every eval run is saved with its prompt version, guideline version and model, so each reported
number can be traced to the exact configuration.

## Limitations

- Main labels come from one annotator; the second annotator labeled a 50-job sample and was less
  experienced with CI logs. Inter-annotator agreement is moderate (κ = 0.52).
- Adjudication favored the main annotator, who also wrote the guideline and the prompt.
- Dev and test1 labels were made with AI assistance; for some test2 items the root-cause text was
  drafted with AI help (categories and evidence were chosen by the annotator).
- The prompt was developed on Flash-Lite's dev errors. Opus was run through the Claude Code CLI,
  which adds its own hidden preamble and allows no temperature setting; the agent mode was not run
  for Opus.
- Data covers popular open-source projects and a 90-day window; some monorepo jobs are not Flutter
  jobs.
- The dataset is not yet public; a release of labels and job IDs is planned.

## Roadmap

- [x] Phase 0: dataset and labeling tool
- [x] Phase 1: LLM analyzer, baseline, held-out evaluation
- [x] Phase 2: tool-using agent and ablation
- [x] 150-item held-out test set, second annotator, LLM annotators, adjudication
- [x] Stronger-model comparison (Claude Opus 5.5)
- [ ] Literature review, paper preprint, dataset release
- [ ] Phase 6: security study (prompt injection through CI logs)
- [ ] Phases 3–5, 7: RAG, fix generation in a sandbox, full benchmark, GitHub App

## Author

Abu Sayed Chowdhury · [Portfolio](https://ascemon.github.io/Portfolio) ·
ORCID [0009-0004-8061-4447](https://orcid.org/0009-0004-8061-4447)
