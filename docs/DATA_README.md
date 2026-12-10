# CI Doctor for Mobile: Paper 1 replication data (v1.0)

DOI: https://doi.org/10.5281/zenodo.25047507
Code: https://github.com/AscEmon/ci-doctor (release v1.0-paper1)
Paper: Chowdhury, M.A.S., Oishi, N.N. (2026). CI Doctor: Diagnosing Mobile CI Failures with Large Language Models. arXiv preprint.

## Contents

- `manifest.csv`: one row per log file, with job_id, repo, run_id, split, path and SHA-256.
- `logs/`: redacted GitHub Actions logs of the 232 labeled failed jobs (dev 57, test1 25, test2 150), sampled from 528 mined jobs in public open-source Flutter repositories. One folder per repository (`owner__repo`).
- `labels/labels.jsonl`: the current human labels. Every change made after freezing is recorded in `labels/frozen/changes.log`.
- `labels/labels_frozen_2026-11-29.jsonl` and `labels/frozen/`: the frozen test2 label snapshots and their SHA-256 hashes.
- `labels/labels_najmun.jsonl` and `labels/sample_najmun.json`: the second annotator's labels on the reliability sample (n = 45).
- `labels/labels_adjudicated.jsonl`: the adjudicated labels.
- `labels/labels_llm-*.jsonl`: labels from the LLM annotators (not ground truth).
- `eval_runs/`: the saved evaluation runs, with every model prediction used in the paper's tables.

## Redaction

Every log was processed by the CI Doctor secret redactor (version 4) and then scanned with gitleaks. In the archived logs, gitleaks still flags only cache keys, which are not secrets.

## License and takedown

The labels and annotations are released under CC BY 4.0. Copyright in each log's text remains with its original project. If you maintain one of these repositories and want its logs removed, email sayedemonchy@gmail.com and we will remove them in the next version of this dataset.
