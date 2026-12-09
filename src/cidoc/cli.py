"""Typer entrypoint for the `cidoc` command."""

import random
import sqlite3
from dataclasses import asdict, replace
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Annotated, Literal

import typer
from rich.console import Console
from rich.table import Table
from rich.text import Text

from cidoc.agent.budget import BudgetedToolProvider
from cidoc.agent.display import render_agent_input, render_evidence_files, render_trajectory
from cidoc.agent.loop import DEFAULT_MAX_STEPS, run_agent_cached
from cidoc.agent.runtime import (
    agent_setup,
    job_context,
    make_toolbox,
    open_tools_github,
    parse_tool_names,
)
from cidoc.agent.tools import TOOLS, UnknownToolError
from cidoc.analyze.cache import ResponseCache, analyze_cached
from cidoc.analyze.costguard import (
    BudgetedProvider,
    BudgetExceededError,
    CostGuard,
    estimate_run,
)
from cidoc.analyze.display import render_input, render_outputs, render_result, render_usage
from cidoc.analyze.inputs import AnalysisInput, InputError, resolve_input
from cidoc.analyze.preprocess import preprocess
from cidoc.analyze.prompt import GuidelineError, Prompt, load_prompt
from cidoc.annotator.cache import CACHE_DIRNAME, AnnotationCache
from cidoc.annotator.fix import fetch_fix_summary, load_fix_shas
from cidoc.annotator.prompt import DEFAULT_TOKEN_BUDGET as ANNOTATOR_TOKEN_BUDGET
from cidoc.annotator.prompt import FixSummary, load_annotator_prompt
from cidoc.annotator.runner import (
    ANALYZER_FAMILY,
    AnnotationTask,
    ContextCapError,
    MixedPromptVersionError,
    ProtectedPathError,
    PurgePlan,
    RunContext,
    guard_output_path,
    llm_annotator_name,
    model_family,
    plan_annotation,
    plan_purge,
    purge,
    run_annotation,
)
from cidoc.config import MissingGeminiKeyError, MissingOAIBaseUrlError, get_settings
from cidoc.db import DB_FILENAME, connect
from cidoc.eval.baseline import REGEX_BASELINE, Predictor, RegexBaseline
from cidoc.eval.compare import compare_runs
from cidoc.eval.display import (
    render_comparison,
    render_estimate,
    render_item,
    render_items,
    render_summary,
    select_items,
)
from cidoc.eval.metrics import compute_metrics
from cidoc.eval.results import RunInfo, load_run, run_path, write_run
from cidoc.eval.runner import (
    ALL_SPLITS,
    AgentPredictor,
    CachedPredictor,
    LLMPredictor,
    load_cases,
    plan_agent_run,
    plan_run,
    run_eval,
)
from cidoc.github_client import GitHubClient
from cidoc.labeling.adjudicate import (
    ADJUDICATED_FILENAME,
    RESOLUTIONS,
    LLMLabelsError,
    agreed_record,
    answers,
    append_record,
    check_human_labels,
    guard_adjudication_output,
    load_records,
    resolution_counts,
    run_adjudication,
)
from cidoc.labeling.adjudicate import (
    ProtectedPathError as AdjudicationPathError,
)
from cidoc.labeling.adjudicate import (
    plan as adjudication_plan,
)
from cidoc.labeling.agreement import compute_agreement
from cidoc.labeling.display import render_agreement, render_multi_agreement
from cidoc.labeling.freeze import (
    CHANGES_LOG,
    FreezeError,
    current_records,
    freeze_split,
    frozen_in,
    load_freezes,
    log_change,
    verify_frozen,
)
from cidoc.labeling.labels import (
    CATEGORIES,
    DEV_SPLIT,
    LABELS_FILENAME,
    MAIN_ANNOTATOR,
    SKIP_CATEGORY,
    SPLITS,
    TEST2_SPLIT,
    LabelNotFoundError,
    StoredLabel,
    agreement_sample,
    annotator_filename,
    find_label,
    load_labels,
    newest_labels,
    replace_label_line,
    skip_record,
)
from cidoc.labeling.manifest import (
    ManifestError,
    SampleManifest,
    check_matches,
    file_sha256,
    load_manifest,
    manifest_filename,
    manifest_for_labels,
    write_manifest,
)
from cidoc.labeling.multi_agreement import (
    AnnotatorFile,
    annotator_name,
    build_annotator,
    compute_multi_agreement,
)
from cidoc.labeling.session import (
    Candidate,
    QuitRequestedError,
    ViewToggle,
    candidate_for_label,
    cap_per_run,
    count_unlabeled_over_redacted,
    edit_one,
    label_one,
    load_candidates,
    pick_stratified,
    read_key,
    render_header,
    run_session,
)
from cidoc.llm.base import LLMError, UsageLimitError
from cidoc.llm.claude_cli import ClaudeCliProvider, is_claude_cli_model
from cidoc.llm.factory import PROVIDERS, create_provider, create_tool_provider
from cidoc.logview import build_focus_view, build_view, clean_log, read_log
from cidoc.miner.discover import RepoInfo, discover
from cidoc.miner.prune import apply_prune, plan_prune
from cidoc.miner.redaction_report import (
    CONTEXT_CHARS,
    EXAMPLES_PER_RULE,
    RedactionReport,
    build_redaction_report,
    collect_redaction_report,
)
from cidoc.miner.refetch import (
    RefetchTarget,
    count_over_redacted,
    find_refetch_targets,
    preview_refetch,
    refetch_logs,
)
from cidoc.miner.reredact import MAX_EXAMPLES, find_reredact_targets, reredact_logs
from cidoc.miner.rules import RepoExcludes, load_repo_excludes
from cidoc.miner.runs import FailedJob, mine_repo, repos_to_mine
from cidoc.miner.seeds import SEED_FILENAME, add_seed_repos
from cidoc.miner.stats import collect_stats, pct
from cidoc.redact import REDACTOR_VERSION

app = typer.Typer(
    help="ci-doctor: diagnose CI failures from GitHub Actions logs.", no_args_is_help=True
)
mine_app = typer.Typer(help="Collect failed GitHub Actions runs.", no_args_is_help=True)
app.add_typer(mine_app, name="mine")
console = Console()


def open_db() -> sqlite3.Connection:
    return connect(get_settings().data_dir / DB_FILENAME)


def open_github() -> GitHubClient:
    settings = get_settings()
    return GitHubClient(settings.github_token, base_url=settings.github_api_url)


def load_excludes() -> RepoExcludes:
    try:
        return load_repo_excludes(get_settings().data_dir)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(2) from None


def report_excluded(name: str, reason: str) -> None:
    console.print(f"[dim]excluded[/dim] {name} ({reason})")


@app.callback()
def main() -> None:
    """ci-doctor command line interface."""


@app.command("version")
def show_version() -> None:
    """Print the installed ci-doctor version."""
    console.print(version("ci-doctor"))


@app.command("eval")
def eval_command(
    model: Annotated[
        str | None,
        typer.Option(help=f"LLM model, or {REGEX_BASELINE} (default: CIDOC_MODEL)."),
    ] = None,
    limit: Annotated[
        int | None, typer.Option(min=1, help="Only the first N labels (in labels.jsonl order).")
    ] = None,
    split: Annotated[
        str,
        typer.Option(help="Which labels to score: dev, test1, test2 or all (missing = dev)."),
    ] = DEV_SPLIT,
    refresh: Annotated[
        bool, typer.Option("--refresh", help="Ignore cached results and call the API again.")
    ] = False,
    max_cost: Annotated[
        float | None,
        typer.Option(
            "--max-cost",
            min=0,
            help="Stop before a call whose estimated cost would push the run past this USD.",
        ),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Estimate tokens, cost and duration; make no API calls."),
    ] = False,
    compare: Annotated[
        tuple[Path, Path] | None,
        typer.Option(
            "--compare",
            metavar="A.json B.json",
            help="Compare two saved runs (metric deltas, disagreements) instead of running.",
        ),
    ] = None,
    show: Annotated[
        Path | None,
        typer.Option(
            "--show",
            metavar="RUN.json",
            help="Print a saved run item by item (label next to prediction) instead of running.",
        ),
    ] = None,
    wrong: Annotated[
        bool, typer.Option("--wrong", help="With --show: only items predicted wrong.")
    ] = False,
    job: Annotated[int | None, typer.Option("--job", help="With --show: only this job id.")] = None,
    agent: Annotated[
        bool,
        typer.Option("--agent", help="Score the Phase 2 agent (tools before answering)."),
    ] = False,
    max_steps: Annotated[
        int | None,
        typer.Option(
            "--max-steps",
            min=1,
            help=f"With --agent: tool calls allowed per item (default {DEFAULT_MAX_STEPS}).",
        ),
    ] = None,
    tools: Annotated[
        str | None,
        typer.Option(
            "--tools",
            metavar="a,b,...",
            help="With --agent: only these tools, or none (default all).",
        ),
    ] = None,
    labels_file: Annotated[
        Path | None,
        typer.Option(
            "--labels",
            help="Score against another annotator's labels (e.g. data/labels_<name>.jsonl)"
            " instead of labels.jsonl, using cached predictions only: no API calls."
            " Their skips are left out.",
        ),
    ] = None,
    manifest: Annotated[
        Path | None,
        typer.Option(
            "--manifest",
            help="Score only the jobs in this sample manifest (e.g. data/sample_<name>.json).",
        ),
    ] = None,
) -> None:
    """Score a model against the human labels and save the run to data/eval_runs/.

    Resumable: items already in the response cache cost nothing. An item whose API call
    still fails after retries is recorded as not scored and the run goes on; a re-run
    retries it. Only --max-cost and Ctrl-C stop the run early, after saving what it
    scored. Exit code 1 if anything was not scored, 130 after Ctrl-C.
    """
    settings = get_settings()
    if split not in (*SPLITS, ALL_SPLITS):
        console.print(f"[red]--split must be one of {', '.join((*SPLITS, ALL_SPLITS))}.[/red]")
        raise typer.Exit(2)
    if show is not None and compare is not None:
        console.print("[red]Use --show or --compare, not both.[/red]")
        raise typer.Exit(2)
    if (wrong or job is not None) and show is None:
        console.print("[red]--wrong and --job only apply to --show.[/red]")
        raise typer.Exit(2)
    if not agent and (max_steps is not None or tools is not None):
        console.print("[red]--max-steps and --tools only apply to --agent.[/red]")
        raise typer.Exit(2)
    if (labels_file is not None or manifest is not None) and (show or compare):
        console.print("[red]--labels and --manifest apply to a run, not --show/--compare.[/red]")
        raise typer.Exit(2)
    if labels_file is not None and (refresh or dry_run):
        console.print(
            "[red]--labels scores cached predictions only: no --refresh or --dry-run.[/red]"
        )
        raise typer.Exit(2)
    if labels_file is not None and not labels_file.exists():
        console.print(f"[red]{labels_file} does not exist.[/red]")
        raise typer.Exit(2)
    jobs = eval_manifest_jobs(manifest, split) if manifest is not None else None
    try:
        tool_names = parse_tool_names(tools)
    except UnknownToolError as exc:
        console.print(Text(str(exc), style="red"))
        raise typer.Exit(2) from None
    if show is not None:
        try:
            saved = load_run(show)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            console.print(Text(f"cannot read run file: {exc}", style="red"))
            raise typer.Exit(2) from None
        if job is not None and all(item.job_id != job for item in saved.items):
            console.print(Text(f"job {job} is not in {show}", style="red"))
            raise typer.Exit(2)
        items = select_items(saved.items, wrong, job)
        root_causes = {
            label.job_id: label.root_cause
            for label in load_labels(settings.data_dir / LABELS_FILENAME)
        }
        render_items(console, saved, items, root_causes, show_trajectory=job is not None)
        unscored = sum(item.error is not None for item in saved.items)
        wrong_total = sum(item.error is None and not item.correct for item in saved.items)
        console.print(
            Text(
                f"Showing {len(items)} of {len(saved.items)} items"
                f" ({wrong_total} wrong, {unscored} not scored).",
                style="dim",
            )
        )
        return
    if compare is not None:
        try:
            run_a, run_b = load_run(compare[0]), load_run(compare[1])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            console.print(Text(f"cannot read run file: {exc}", style="red"))
            raise typer.Exit(2) from None
        labels = newest_labels(load_labels(settings.data_dir / LABELS_FILENAME))
        comparison = compare_runs(run_a, run_b, settings.price_for, labels)
        render_comparison(console, run_a, run_b, comparison)
        return
    try:
        prompt = load_prompt()
    except GuidelineError as exc:
        console.print(Text(str(exc), style="red"))
        raise typer.Exit(2) from None
    name = model or settings.cidoc_model
    baseline = name == REGEX_BASELINE
    if agent and is_claude_cli_model(name):
        console.print("[red]--agent needs a Gemini model; claude-cli has no tool calling.[/red]")
        raise typer.Exit(2)
    if baseline and agent:
        console.print(f"[red]--agent needs an LLM model, not {REGEX_BASELINE}.[/red]")
        raise typer.Exit(2)
    setup = (
        agent_setup(prompt, tool_names, max_steps, settings.cidoc_agent_max_input)
        if agent
        else None
    )
    price = settings.price_for(name)
    if max_cost is not None and not baseline and price is None:
        console.print(Text(f"--max-cost needs a price for {name}: set CIDOC_PRICES.", "red"))
        raise typer.Exit(2)

    loaded = load_cases(settings.data_dir, open_db, limit, split, labels_file, jobs)
    if jobs is not None:
        source = labels_file or settings.data_dir / LABELS_FILENAME
        console.print(
            f"{manifest}: {loaded.labels_total} of {len(jobs)} jobs have a {split} label in"
            f" {source}; {len(jobs) - loaded.labels_total} skipped or unlabeled there"
            " are left out."
        )
    if loaded.missing:
        console.print(
            f"[yellow]{len(loaded.missing)} labeled jobs have no log and are not scored:[/yellow]"
            f" {', '.join(map(str, loaded.missing))}"
        )
    if not loaded.cases:
        console.print(f"[red]No labeled jobs with logs to evaluate in the {split} split.[/red]")
        raise typer.Exit(1)

    budget = settings.cidoc_token_budget
    cache = ResponseCache.in_data_dir(settings.data_dir)
    if dry_run:
        if baseline:
            console.print(
                f"dry run: {REGEX_BASELINE}, {split} split, {len(loaded.cases)} items,"
                " no API calls, $0"
            )
            return
        if setup is not None:
            plan = plan_agent_run(
                loaded.cases, setup, cache, name, budget, open_db, refresh=refresh
            )
        else:
            plan = plan_run(loaded.cases, prompt, cache, name, budget, refresh=refresh)
        estimate = estimate_run(
            plan.calls, plan.cached, price, settings.cidoc_rpm, items=len(loaded.cases)
        )
        render_estimate(
            console,
            name,
            estimate,
            settings.cidoc_rpm,
            plan.calls,
            price,
            max_cost,
            max_steps=(setup.limits.max_steps if setup.tools else 0) if setup else None,
        )
        return

    predictor: Predictor
    github: GitHubClient | None = None
    cli_info: tuple[str, str] | None = None
    not_cached: list[int] = []
    if baseline:
        predictor, prompt_version, run_budget = RegexBaseline(), None, None
    elif labels_file is not None:
        cached_only = CachedPredictor(name, prompt, cache, budget, agent=setup, open_db=open_db)
        hits = [case for case in loaded.cases if cached_only.cached(case.source)]
        hit_ids = {case.label.job_id for case in hits}
        not_cached = [
            case.label.job_id for case in loaded.cases if case.label.job_id not in hit_ids
        ]
        if not_cached:
            console.print(
                f"[yellow]{len(not_cached)} jobs have no cached prediction from {name} and are"
                " not scored (--labels makes no API calls):[/yellow]"
                f" {', '.join(map(str, not_cached))}"
                f"\n[yellow]Score them first: cidoc eval --model {name} --split {split}"
                f"{' --agent' if agent else ''}[/yellow]"
            )
        if not hits:
            console.print(f"[red]No cached predictions from {name} to score.[/red]")
            raise typer.Exit(1)
        loaded = replace(loaded, cases=hits)
        predictor = cached_only
        prompt_version = setup.prompt.version if setup else prompt.version
        run_budget = budget
    elif setup is not None:
        try:
            tool_provider = create_tool_provider(settings, name)
        except MissingGeminiKeyError as exc:
            console.print(Text(str(exc), style="red"))
            raise typer.Exit(2) from None
        if max_cost is not None and price is not None:
            tool_provider = BudgetedToolProvider(tool_provider, CostGuard(max_cost, price))
        github = open_tools_github(settings.github_token, settings.github_api_url)
        predictor = AgentPredictor(
            tool_provider,
            setup,
            cache,
            budget,
            settings.data_dir,
            open_db,
            github,
            price=price,
            refresh=refresh,
        )
        prompt_version, run_budget = setup.prompt.version, budget
    else:
        try:
            provider = create_provider(settings, name)
        except (MissingGeminiKeyError, ValueError) as exc:
            console.print(Text(str(exc), style="red"))
            raise typer.Exit(2) from None
        if isinstance(provider, ClaudeCliProvider):
            try:
                cli_info = (provider.cli_version, provider.system_prompt_method)
            except LLMError as exc:
                console.print(Text(str(exc), style="red"))
                raise typer.Exit(2) from None
            console.print(
                f"[dim]claude CLI {cli_info[0]}; system prompt via {cli_info[1]};"
                " isolated temp dir, no tools, no MCP, one session per call.[/dim]"
            )
        if max_cost is not None and price is not None:
            provider = BudgetedProvider(provider, CostGuard(max_cost, price))
        predictor = LLMPredictor(provider, prompt, cache, budget, refresh=refresh)
        prompt_version, run_budget = prompt.version, budget

    total = len(loaded.cases)
    try:
        outcome = run_eval(
            loaded.cases,
            predictor,
            on_item=lambda n, item: render_item(console, n, total, item),
            stop_on=(BudgetExceededError, UsageLimitError),
        )
    finally:
        if github is not None:
            github.close()
    metrics = compute_metrics(outcome.items, price)
    info = RunInfo(
        model=predictor.name,
        created_at=datetime.now(UTC).isoformat(),
        prompt_version=prompt_version,
        guideline_hash=prompt.guideline_hash,
        token_budget=run_budget,
        labels_total=loaded.labels_total,
        complete=outcome.stopped is None,
        stopped=outcome.stopped,
        missing=loaded.missing,
        split=split,
        agent=setup is not None,
        tools=setup.tools if setup else None,
        max_steps=setup.limits.max_steps if setup else None,
        cli_version=cli_info[0] if cli_info else None,
        system_prompt_method=cli_info[1] if cli_info else None,
        labels_file=str(labels_file) if labels_file is not None else None,
        manifest=str(manifest) if manifest is not None else None,
        not_cached=not_cached,
    )
    path = run_path(settings.data_dir, predictor.name, datetime.now(UTC), agent=info.agent)
    write_run(path, info, outcome.items, metrics)
    render_summary(console, info, metrics)
    if outcome.stopped:
        console.print(
            Text(
                f"Stopped after {len(outcome.items)} of {total}: {outcome.stopped}\n"
                "Saved the partial run; run the same command again to resume from the cache.",
                style="yellow",
            )
        )
    if outcome.errored:
        console.print(
            Text(
                f"{outcome.errored} items failed after retries and were not scored"
                " (left out of the metrics, not cached); run again to retry them.",
                style="yellow",
            )
        )
    console.print(f"Saved {path}")
    if outcome.interrupted:
        raise typer.Exit(130)
    if outcome.stopped or outcome.errored or not_cached:
        raise typer.Exit(1)


def eval_manifest_jobs(path: Path, split: str) -> frozenset[int]:
    """The job ids of a manifest for `cidoc eval --split`; exits 2 on a split mismatch."""
    if not path.exists():
        console.print(f"[red]{path} does not exist.[/red]")
        raise typer.Exit(2)
    try:
        saved = load_manifest(path)
    except ManifestError as exc:
        console.print(Text(str(exc), style="red"))
        raise typer.Exit(2) from None
    if split not in (ALL_SPLITS, saved.split):
        console.print(f"[red]{path} samples the {saved.split} split, not --split {split}.[/red]")
        raise typer.Exit(2)
    return frozenset(saved.job_ids)


@app.command("analyze")
def analyze(
    target: Annotated[
        str, typer.Argument(help="A job log file (.log.gz or text), or a stored job id.")
    ],
    model: Annotated[
        str | None, typer.Option(help="LLM model to use (default: CIDOC_MODEL).")
    ] = None,
    budget: Annotated[
        int | None,
        typer.Option(min=1, help="Token budget for the log excerpt (default: CIDOC_TOKEN_BUDGET)."),
    ] = None,
    refresh: Annotated[
        bool, typer.Option("--refresh", help="Ignore a cached result and call the API again.")
    ] = False,
    max_cost: Annotated[
        float | None,
        typer.Option(
            "--max-cost",
            min=0,
            help="Stop before a call whose estimated cost would exceed this many USD.",
        ),
    ] = None,
    show_input: Annotated[
        bool,
        typer.Option(
            "--show-input",
            help="Print the exact system instruction and log sent, then the raw model output.",
        ),
    ] = False,
    no_call: Annotated[
        bool,
        typer.Option(
            "--no-call", help="Print what would be sent and stop: no API call, no key needed."
        ),
    ] = False,
    agent: Annotated[
        bool,
        typer.Option(
            "--agent",
            help="Phase 2: let the model call read-only tools (repo files, run context,"
            " full log) before it answers. Needs a stored job id.",
        ),
    ] = False,
    max_steps: Annotated[
        int | None,
        typer.Option(
            "--max-steps",
            min=1,
            help=f"With --agent: tool calls allowed (default {DEFAULT_MAX_STEPS}).",
        ),
    ] = None,
    tools: Annotated[
        str | None,
        typer.Option(
            "--tools",
            metavar="a,b,...",
            help=f"With --agent: only these tools, or none (default all: {','.join(TOOLS)}).",
        ),
    ] = None,
) -> None:
    """Diagnose one failed job with the LLM."""
    settings = get_settings()
    if not agent and (max_steps is not None or tools is not None):
        console.print("[red]--max-steps and --tools only apply to --agent.[/red]")
        raise typer.Exit(2)
    try:
        source = resolve_input(target, settings.data_dir, open_db)
        prompt = load_prompt()
        tool_names = parse_tool_names(tools)
    except (InputError, GuidelineError, UnknownToolError) as exc:
        console.print(Text(str(exc), style="red"))
        raise typer.Exit(2) from None
    name = model or settings.cidoc_model
    if agent:
        analyze_agent(
            source, prompt, name, budget, refresh, max_cost, show_input, no_call, tool_names,
            max_steps,
        )  # fmt: skip
        return
    if source.redactions:
        console.print(f"[yellow]Masked {source.redactions} secret-looking values before sending.")
    if source.renumbered:
        console.print("[yellow]Redaction joined lines: line numbers refer to the redacted log.")

    log = preprocess(source.text, source.failed_steps, budget or settings.cidoc_token_budget)
    console.print(
        Text(
            f"{source.source}: {log.total_lines} lines, ~{log.estimated_tokens} tokens sent"
            f" (prompt {prompt.version}, model {name})",
            style="dim",
        )
    )
    if show_input or no_call:
        render_input(console, prompt, log, name)
    if no_call:
        return

    try:
        provider = create_provider(settings, model)
    except (MissingGeminiKeyError, ValueError) as exc:
        console.print(Text(str(exc), style="red"))
        raise typer.Exit(2) from None
    price = settings.price_for(provider.model)
    if max_cost is not None:
        if price is None:
            console.print(
                Text(f"--max-cost needs a price for {provider.model}: set CIDOC_PRICES.", "red")
            )
            raise typer.Exit(2)
        provider = BudgetedProvider(provider, CostGuard(max_cost, price))
    try:
        cache = ResponseCache.in_data_dir(settings.data_dir)
        result = analyze_cached(provider, log, prompt, cache, refresh=refresh)
    except BudgetExceededError as exc:
        console.print(Text(f"Stopped: {exc}", style="yellow"))
        raise typer.Exit(1) from None
    except LLMError as exc:
        console.print(Text(str(exc), style="red"))
        raise typer.Exit(1) from None
    if show_input:
        render_outputs(console, result)
    render_result(console, result, clean_log(source.text))
    render_usage(console, result, price)
    if not result.ok:
        raise typer.Exit(1)


def analyze_agent(
    source: AnalysisInput,
    base: Prompt,
    name: str,
    budget: int | None,
    refresh: bool,
    max_cost: float | None,
    show_input: bool,
    no_call: bool,
    tool_names: list[str] | None,
    max_steps: int | None,
) -> None:
    """`cidoc analyze --agent`: run the agent and print its trajectory and diagnosis."""
    settings = get_settings()
    if source.job_id is None:
        console.print(
            Text("--agent needs a stored job id: its tools read the job's run and repo.", "red")
        )
        raise typer.Exit(2)
    setup = agent_setup(base, tool_names, max_steps, settings.cidoc_agent_max_input)
    log = preprocess(source.text, source.failed_steps, budget or settings.cidoc_token_budget)
    console.print(
        Text(
            f"{source.source}: {log.total_lines} lines, ~{log.estimated_tokens} tokens of"
            f" excerpt (agent prompt {setup.prompt.version}, model {name},"
            f" tools {','.join(setup.tools) or 'none'}, max {setup.limits.max_steps} steps)",
            style="dim",
        )
    )
    if show_input or no_call:
        render_agent_input(console, setup.prompt, log, name)
    if no_call:
        return
    try:
        provider = create_tool_provider(settings, name)
    except MissingGeminiKeyError as exc:
        console.print(Text(str(exc), style="red"))
        raise typer.Exit(2) from None
    price = settings.price_for(provider.model)
    if max_cost is not None:
        if price is None:
            console.print(
                Text(f"--max-cost needs a price for {provider.model}: set CIDOC_PRICES.", "red")
            )
            raise typer.Exit(2)
        provider = BudgetedToolProvider(provider, CostGuard(max_cost, price))
    ctx = job_context(source.job_id, source.text, open_db)
    github = open_tools_github(settings.github_token, settings.github_api_url)
    try:
        toolbox = make_toolbox(ctx, github, setup, settings.data_dir)
        result = run_agent_cached(
            provider,
            log,
            setup.prompt,
            toolbox,
            ResponseCache.in_data_dir(settings.data_dir),
            setup.limits,
            price=price,
            refresh=refresh,
        )
    except BudgetExceededError as exc:
        console.print(Text(f"Stopped: {exc}", style="yellow"))
        raise typer.Exit(1) from None
    except LLMError as exc:
        console.print(Text(str(exc), style="red"))
        raise typer.Exit(1) from None
    finally:
        github.close()
    if show_input:
        render_outputs(console, result)
    if result.trajectory is not None:
        render_trajectory(console, result.trajectory, cached=result.cached)
    console.rule("diagnosis", style="cyan")
    render_result(console, result, ctx.log_lines)
    render_evidence_files(console, result)
    if not result.ok:
        raise typer.Exit(1)


@mine_app.command("discover")
def mine_discover(
    limit: Annotated[int, typer.Option(help="Max search results to check (API cap: 1000).")] = 300,
    seed_file: Annotated[
        Path | None,
        typer.Option(help=f"owner/repo list to add as-is (default: <data_dir>/{SEED_FILENAME})."),
    ] = None,
    search: Annotated[bool, typer.Option(help="Run the GitHub search step.")] = True,
) -> None:
    """Find Dart repos with Flutter workflows and store them in the repos table."""

    def report(repo: RepoInfo, kept: bool) -> None:
        mark = "[green]keep[/green]" if kept else "[dim]skip[/dim]"
        console.print(f"{mark} {repo.full_name} ({repo.stars}★)")

    def report_missing(name: str) -> None:
        console.print(f"[yellow]seed not found[/yellow] {name}")

    seed_path = seed_file or get_settings().data_dir / SEED_FILENAME
    if seed_file and not seed_file.exists():
        raise typer.BadParameter(f"{seed_file} does not exist", param_hint="--seed-file")

    excludes = load_excludes()
    now = datetime.now(UTC)
    conn = open_db()
    try:
        with open_github() as client:
            if seed_path.exists():
                seeded = add_seed_repos(
                    client,
                    conn,
                    seed_path,
                    now,
                    on_missing=report_missing,
                    excludes=excludes,
                    on_excluded=report_excluded,
                )
                console.print(f"Added {seeded} seed repos from {seed_path}.")
            if search:
                added = discover(
                    client,
                    conn,
                    now,
                    limit,
                    on_checked=report,
                    excludes=excludes,
                    on_excluded=report_excluded,
                )
                console.print(f"Added {added} repos from search.")
    finally:
        conn.close()


@mine_app.command("runs")
def mine_runs(
    max_per_repo: Annotated[
        int, typer.Option(help="Max failed runs to mine per repo (last 90 days).")
    ] = 30,
    repo: Annotated[
        list[str] | None, typer.Option(help="Only mine these owner/repo names (repeatable).")
    ] = None,
) -> None:
    """Download logs for failed jobs of every stored repo into the failures table."""
    data_dir = get_settings().data_dir
    excludes = load_excludes()
    now = datetime.now(UTC)

    def report_excluded_job(job_id: int, reason: str) -> None:
        console.print(f"  [dim]out of scope[/dim] job {job_id}: {reason}")

    def report(job: FailedJob | None, job_id: int) -> None:
        if job is None:
            console.print(f"  [yellow]log expired[/yellow] job {job_id}")
            return
        steps = ", ".join(job.failed_steps) or "?"
        console.print(f"  job {job_id} [{job.runner_os or '?'}] {job.workflow_name}: {steps}")

    conn = open_db()
    try:
        targets = repo or repos_to_mine(conn)
        with open_github() as client:
            for name in targets:
                reason = excludes.reason(name)
                if reason:
                    report_excluded(name, reason)
                    continue
                console.print(f"[bold]{name}[/bold]")
                result = mine_repo(
                    client,
                    conn,
                    data_dir,
                    name,
                    now,
                    max_per_repo,
                    report,
                    on_excluded=report_excluded_job,
                )
                console.print(f"  stored {result.stored} new failed jobs")
                if result.skipped_runs:
                    console.print(
                        f"  [yellow]skipped {result.skipped_runs} runs after errors[/yellow]"
                        " (rerun to retry them)"
                    )
    except KeyboardInterrupt:
        console.print("[yellow]Interrupted.[/yellow] Progress is saved; rerun to resume.")
        raise typer.Exit(130) from None
    finally:
        conn.close()


@mine_app.command("prune")
def mine_prune(
    apply: Annotated[
        bool, typer.Option("--apply", help="Actually delete. Without it, only report.")
    ] = False,
) -> None:
    """Remove stored failures and logs that the mining rules now exclude (dry-run by default)."""
    data_dir = get_settings().data_dir
    excludes = load_excludes()
    conn = open_db()
    try:
        plan = plan_prune(conn, excludes, data_dir)
        if plan.empty:
            console.print("Nothing to prune.")
            return

        verb = "Removing" if apply else "Would remove"
        table = Table(title=f"{verb} {len(plan.failures)} failed jobs")
        table.add_column("reason")
        table.add_column("jobs", justify="right")
        for reason, count in plan.counts_by_reason():
            table.add_row(reason, str(count))
        console.print(table)
        if plan.repos:
            console.print(f"{verb} {len(plan.repos)} excluded repos from the repos table:")
            for name, reason in plan.repos:
                console.print(f"  {name} ({reason})")

        labeled = {
            lbl.job_id
            for lbl in load_labels(data_dir / LABELS_FILENAME)
            if lbl.category != SKIP_CATEGORY
        }
        pruned_labeled = sum(f.job_id in labeled for f in plan.failures)
        if pruned_labeled:
            console.print(
                f"[yellow]{pruned_labeled} of these jobs are in {LABELS_FILENAME}.[/yellow]"
                " Their labels are kept; they will no longer match a stored failure."
            )

        if not apply:
            console.print("Dry run: nothing deleted. Rerun with --apply to delete.")
            return
        result = apply_prune(conn, data_dir, plan)
    finally:
        conn.close()
    console.print(
        f"Deleted {result.failures} failures, {result.log_files} log files, "
        f"{result.mined_runs} mined-run markers, {result.repos} repos."
    )


@mine_app.command("redaction-report")
def mine_redaction_report(
    examples: Annotated[
        int, typer.Option(help="Random masked examples to show per rule.")
    ] = EXAMPLES_PER_RULE,
    context: Annotated[
        int, typer.Option(help="Characters of log context either side of each mask.")
    ] = CONTEXT_CHARS,
    seed: Annotated[int | None, typer.Option(help="Random seed for reproducible examples.")] = None,
) -> None:
    """Audit redactions: counts per rule and masked examples in context (never unmasked)."""
    data_dir = get_settings().data_dir
    conn = open_db()
    try:
        rng = random.Random(seed)  # noqa: S311 - sampling order only, not security
        report = collect_redaction_report(conn, data_dir, rng, examples, context)
    finally:
        conn.close()

    print_redaction_report(report, empty="No redactions in stored logs.")


def print_redaction_report(report: RedactionReport, empty: str) -> None:
    """Counts per rule, then masked examples. Shared by redaction-report and refetch preview."""
    if not report.rules:
        console.print(empty)
    else:
        table = Table(title=f"Redactions in {report.logs_with_redactions} logs")
        table.add_column("rule")
        table.add_column("redactions", justify="right")
        table.add_column("logs", justify="right")
        for rule in report.rules:
            table.add_row(rule.rule, str(rule.redactions), str(rule.logs))
        console.print(table)
    if report.logs_counted_from_markers:
        console.print(
            f"[dim]{report.logs_counted_from_markers} logs predate per-rule tracking;"
            " their counts come from the masks in the stored log.[/dim]"
        )
    if report.logs_missing:
        console.print(
            f"[yellow]{len(report.logs_missing)} log files are missing[/yellow] and were skipped."
        )

    for rule in report.rules:
        console.print(f"\n[bold]{rule.rule}[/bold] ({len(rule.examples)} examples)")
        for ex in rule.examples:
            # Logs are untrusted text: print without markup so [REDACTED:...] and any
            # bracketed log content render literally.
            console.print(
                Text.assemble((f"  {ex.repo} job {ex.job_id} L{ex.line_no}: ", "dim"), ex.snippet)
            )


@mine_app.command("refetch")
def mine_refetch(
    only_redacted: Annotated[
        bool,
        typer.Option(
            "--only-redacted",
            help="Refetch logs that older rules masked with a generic (heuristic) rule.",
        ),
    ] = False,
    apply: Annotated[
        bool, typer.Option("--apply", help="Actually download. Without it, only report.")
    ] = False,
    preview: Annotated[
        int | None,
        typer.Option(
            min=1,
            help="Download N random targets, redact in memory and report. Writes nothing.",
        ),
    ] = None,
    examples: Annotated[
        int, typer.Option(help="Preview: masked examples to show per rule.")
    ] = EXAMPLES_PER_RULE,
    seed: Annotated[int | None, typer.Option(help="Preview: random seed for the sample.")] = None,
) -> None:
    """Re-download over-redacted logs and redact them with the current rules (dry-run default)."""
    if not only_redacted:
        console.print("[red]Only --only-redacted is supported for now.[/red]")
        raise typer.Exit(2)
    if preview is not None and apply:
        console.print("[red]--preview writes nothing; drop --apply to preview.[/red]")
        raise typer.Exit(2)
    data_dir = get_settings().data_dir
    conn = open_db()
    try:
        targets = find_refetch_targets(conn, data_dir)
        already = count_over_redacted(conn)
        if already:
            console.print(
                f"[dim]{already} logs are already marked over_redacted (expired on GitHub);"
                " skipped.[/dim]"
            )
        if not targets:
            console.print("Nothing to refetch.")
            return
        repos = len({t.repo for t in targets})
        if preview is not None:
            run_refetch_preview(data_dir, targets, preview, examples, seed)
            return
        if not apply:
            console.print(
                f"Would refetch {len(targets)} logs from {repos} repos."
                " Dry run: nothing downloaded. Rerun with --apply to refetch."
            )
            return

        def report_expired(target: RefetchTarget) -> None:
            console.print(
                f"  [yellow]expired[/yellow] {target.repo} job {target.job_id}:"
                " kept old log, marked over_redacted"
            )

        console.print(f"Refetching {len(targets)} logs from {repos} repos...")
        try:
            with open_github() as client:
                result = refetch_logs(client, conn, data_dir, targets, on_expired=report_expired)
        except KeyboardInterrupt:
            console.print("[yellow]Interrupted.[/yellow] Finished logs are saved; rerun to resume.")
            raise typer.Exit(130) from None
    finally:
        conn.close()
    console.print(
        f"Refetched {result.refetched}, expired {result.expired}, failed {len(result.failed)}."
    )
    if result.failed:
        console.print("[yellow]Failed logs are unchanged; rerun to retry them.[/yellow]")


@mine_app.command("reredact")
def mine_reredact(
    apply: Annotated[
        bool,
        typer.Option(
            "--apply/--dry-run",
            help="Write the re-redacted logs and update the DB. Default: dry run.",
        ),
    ] = False,
    examples: Annotated[
        int, typer.Option(min=0, help="Masked example lines to show.")
    ] = MAX_EXAMPLES,
) -> None:
    """Re-apply the current redactor to stored logs from older redactor versions (offline)."""
    data_dir = get_settings().data_dir
    conn = open_db()
    try:
        targets = find_reredact_targets(conn)
        if not targets:
            console.print(f"All stored logs are at redactor version {REDACTOR_VERSION}.")
            return
        result = reredact_logs(conn, data_dir, targets, apply=apply, max_examples=examples)
    finally:
        conn.close()

    console.print(
        f"{result.targets} logs below redactor version {REDACTOR_VERSION};"
        f" {result.changed} have new masks."
    )
    if result.counts:
        table = Table(title="New masks per rule")
        table.add_column("rule")
        table.add_column("redactions", justify="right")
        for rule, n in result.counts.most_common():
            table.add_row(rule, str(n))
        console.print(table)
    for ex in result.examples:
        # Logs are untrusted text: print without markup so masks render literally.
        console.print(
            Text.assemble((f"  {ex.repo} job {ex.job_id} L{ex.line_no}: ", "dim"), ex.snippet)
        )
    for job_id, message in result.errors:
        console.print(f"[red]error[/red] job {job_id}: {message}")
    if apply:
        done = result.targets - len(result.errors)
        console.print(
            f"Rewrote {result.written} logs; {done} rows now at version {REDACTOR_VERSION}."
        )
    else:
        console.print("[dim]Dry run: nothing written. Rerun with --apply to write.[/dim]")
    if result.errors:
        raise typer.Exit(1)


def run_refetch_preview(
    data_dir: Path, targets: list[RefetchTarget], sample: int, examples: int, seed: int | None
) -> None:
    rng = random.Random(seed)  # noqa: S311 - sampling only, not security
    with open_github() as client:
        result = preview_refetch(client, data_dir, targets, sample, rng)
    console.print(
        f"Preview: downloaded {len(result.logs)} of {result.targets} target logs"
        f" (expired {len(result.expired)}, failed {len(result.failed)})."
    )
    console.print("[dim]Nothing written to disk or the DB.[/dim]")
    if result.logs:
        before = ", ".join(f"{rule} {n}" for rule, n in result.stored_counts.most_common())
        console.print(f"Stored versions of these logs: {before or 'no masks'}.")
    report = build_redaction_report(result.logs, rng, examples_per_rule=examples)
    print_redaction_report(report, empty="The current rules mask nothing in these logs.")


def count_table(title: str, label: str, rows: list[tuple[str, int]], total: int) -> Table:
    table = Table(title=title)
    table.add_column(label)
    table.add_column("jobs", justify="right")
    table.add_column("%", justify="right")
    for name, count in rows:
        table.add_row(name, str(count), f"{pct(count, total):.1f}")
    return table


@mine_app.command("stats")
def mine_stats(
    top_steps: Annotated[int, typer.Option(help="How many failed step names to list.")] = 20,
    top_dups: Annotated[
        int, typer.Option(help="How many likely matrix-duplicate runs to list.")
    ] = 10,
) -> None:
    """Summarize mined failures per repo, runner OS, failed step, and run."""
    conn = open_db()
    try:
        stats = collect_stats(conn, top_steps=top_steps)
    finally:
        conn.close()

    console.print(
        f"{stats.jobs} failed jobs across {stats.repos} repos; "
        f"{stats.with_fix} ({pct(stats.with_fix, stats.jobs):.1f}%) have a fix_sha; "
        f"{stats.redactions} secrets redacted."
    )
    console.print(
        f"{stats.runs} unique runs; {stats.jobs_per_run:.2f} failed jobs per run on average."
    )
    if stats.matrix_duplicates:
        console.print(
            f"[yellow]{len(stats.matrix_duplicates)} runs have likely matrix duplicates"
            f"[/yellow] (several jobs failing at the same first step): "
            f"{stats.duplicate_jobs} jobs ({pct(stats.duplicate_jobs, stats.jobs):.1f}%) "
            "are repeats. `cidoc label` samples one job per run by default."
        )

    repos = Table(title="Per repo")
    repos.add_column("repo")
    repos.add_column("jobs", justify="right")
    repos.add_column("with fix_sha", justify="right")
    for r in stats.per_repo:
        repos.add_row(r.repo, str(r.jobs), f"{r.with_fix} ({pct(r.with_fix, r.jobs):.0f}%)")
    console.print(repos)
    console.print(count_table("Per runner OS", "runner_os", stats.per_runner_os, stats.jobs))
    console.print(
        count_table(f"Top {top_steps} failed steps", "step", stats.per_failed_step, stats.jobs)
    )
    if stats.matrix_duplicates:
        dups = Table(title=f"Likely matrix duplicates (top {top_dups})")
        dups.add_column("repo")
        dups.add_column("run_id", justify="right")
        dups.add_column("first failed step")
        dups.add_column("jobs", justify="right")
        for d in stats.matrix_duplicates[:top_dups]:
            dups.add_row(d.repo, str(d.run_id), d.step, str(d.jobs))
        console.print(dups)


label_app = typer.Typer(
    help="Label failures by hand (run without a subcommand to start a session).",
    invoke_without_command=True,
)
app.add_typer(label_app, name="label")


@label_app.callback()
def label(
    ctx: typer.Context,
    n: Annotated[int, typer.Option("--n", help="How many failures to label this session.")] = 50,
    seed: Annotated[int | None, typer.Option(help="Random seed for a reproducible pick.")] = None,
    max_per_run: Annotated[
        int,
        typer.Option(
            min=0,
            help="Max jobs to label per workflow run, counting earlier labels (0 = no limit).",
        ),
    ] = 1,
    include_over_redacted: Annotated[
        bool,
        typer.Option(
            "--include-over-redacted",
            help="Also offer logs marked over_redacted (old masks hid context; log expired).",
        ),
    ] = False,
    split: Annotated[
        str,
        typer.Option(
            help="Split recorded on this session's new labels: dev, test1 or test2."
            " With --annotator: the split the sample is drawn from."
        ),
    ] = TEST2_SPLIT,
    annotator: Annotated[
        str | None,
        typer.Option(
            help="Second-annotator mode: relabel a fixed sample of already-labeled jobs blind"
            " (no first label, hint or prediction); saved to labels_<name>.jsonl."
        ),
    ] = None,
    sample: Annotated[
        int | None,
        typer.Option(min=1, help="With --annotator: how many labeled jobs to sample."),
    ] = None,
) -> None:
    """Label unlabeled failures by hand; answers are appended to labels.jsonl."""
    if ctx.invoked_subcommand is not None:
        return
    if split not in SPLITS:
        console.print(f"[red]--split must be one of {', '.join(SPLITS)}.[/red]")
        raise typer.Exit(2)
    if annotator is not None or sample is not None:
        label_second_annotator(annotator, sample, split, seed)
        return
    data_dir = get_settings().data_dir
    labels_path = data_dir / LABELS_FILENAME

    def warn_bad_line(lineno: int) -> None:
        console.print(f"[yellow]ignoring unreadable line {lineno} in {labels_path}[/yellow]")

    records = load_labels(labels_path, on_bad_line=warn_bad_line)
    # Skip records keep a job from being offered again; only labels count for sampling.
    existing = [lbl for lbl in records if lbl.category != SKIP_CATEGORY]
    skipped_before = len(records) - len(existing)
    conn = open_db()
    try:
        labeled_ids = {lbl.job_id for lbl in records}
        candidates = load_candidates(conn, labeled_ids, include_over_redacted)
        hidden = 0 if include_over_redacted else count_unlabeled_over_redacted(conn, labeled_ids)
    finally:
        conn.close()
    if hidden:
        console.print(
            f"[dim]Skipping {hidden} over-redacted logs"
            " (--include-over-redacted to label them).[/dim]"
        )
    rng = random.Random(seed)  # noqa: S311 - sampling order only, not security
    unlabeled = len(candidates)
    if max_per_run:
        labeled_runs = [(lbl.repo, lbl.run_id) for lbl in existing]
        candidates = cap_per_run(candidates, labeled_runs, max_per_run, rng)
    picks = pick_stratified(candidates, [lbl.repo for lbl in existing], n, rng)
    if not picks:
        console.print("Nothing left to label.")
        return

    capped = ""
    if len(candidates) < unlabeled:
        capped = f" ({len(candidates)} eligible at {max_per_run} per run)"
    console.print(
        f"{len(existing)} labeled and {skipped_before} skipped so far; {unlabeled}"
        f" unlabeled{capped}; picked {len(picks)}."
        f" New labels go to the {split} split."
    )
    result = run_session(
        console,
        picks,
        data_dir,
        labels_path,
        getch=typer.getchar,
        ask=console.input,
        clock=lambda: datetime.now(UTC),
        split=split,
    )
    status = "Stopped" if result.quit else "Done"
    console.print(
        f"{status}: {result.labeled} labeled, {result.skipped} skipped "
        f"({len(existing) + result.labeled} labels total in {labels_path}; skips are recorded"
        " and not offered again). Run again to resume."
    )


def label_second_annotator(name: str | None, n: int | None, split: str, seed: int | None) -> None:
    """Relabel a fixed random sample of `split` labels into labels_<name>.jsonl, blind.

    The first run draws the sample and freezes it in sample_<name>.json; later runs use
    exactly those jobs, even if labels were added since, and skip the ones already done.
    """
    if name is None or n is None or seed is None:
        console.print(
            "[red]Second-annotator mode needs --annotator, --sample and --seed"
            " (they are recorded with the sample and checked when you resume).[/red]"
        )
        raise typer.Exit(2)
    try:
        filename = annotator_filename(name)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(2) from None
    data_dir = get_settings().data_dir
    labels_path = data_dir / LABELS_FILENAME
    primary = newest_labels(load_labels(labels_path))
    manifest_path = data_dir / manifest_filename(name)
    if manifest_path.exists():
        try:
            manifest = load_manifest(manifest_path)
            check_matches(manifest, manifest_path, split, n, seed)
        except ManifestError as exc:
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(2) from None
        if manifest.labels_sha256 != file_sha256(labels_path):
            console.print(
                f"[dim]{LABELS_FILENAME} changed since the sample was drawn;"
                f" using the saved sample in {manifest_path}.[/dim]"
            )
    else:
        drawn = agreement_sample(primary, split, n, seed)
        if not drawn:
            console.print(f"No {split} labels to sample from.")
            return
        manifest = SampleManifest(
            annotator=name,
            split=split,
            sample=n,
            seed=seed,
            job_ids=[lbl.job_id for lbl in drawn],
            labels_sha256=file_sha256(labels_path),
            created_at=datetime.now(UTC).isoformat(),
        )
        write_manifest(manifest_path, manifest)
        pool = sum(lbl.split == split for lbl in primary.values())
        console.print(
            f"Drew {len(drawn)} of {pool} {split} labels (seed {seed}); saved to {manifest_path}."
        )

    missing = [j for j in manifest.job_ids if j not in primary]
    if missing:
        console.print(
            f"[yellow]{len(missing)} sampled jobs no longer have a label in {labels_path}"
            f" and are skipped: {', '.join(map(str, missing))}[/yellow]"
        )
    out_path = data_dir / filename
    done = {lbl.job_id for lbl in load_labels(out_path)}  # labeled or skipped
    picked = [primary[j] for j in manifest.job_ids if j in primary]
    remaining = [lbl for lbl in picked if lbl.job_id not in done]
    console.print(
        f"Annotator {name}: {len(manifest.job_ids)} sampled jobs;"
        f" {len(picked) - len(remaining)} done, {len(remaining)} to go. Saving to {out_path}."
    )
    if not remaining:
        console.print(f"Sample complete. Compare with: cidoc agreement --b {out_path}")
        return
    console.print(
        "[dim]Label from the log and the guideline only: the first label, the hint and"
        " model predictions are not shown.[/dim]"
    )
    conn = open_db()
    try:
        picks = [candidate_for_label(conn, lbl) for lbl in remaining]
    finally:
        conn.close()
    result = run_session(
        console,
        picks,
        data_dir,
        out_path,
        getch=typer.getchar,
        ask=console.input,
        clock=lambda: datetime.now(UTC),
        split=split,
        annotator=name,
    )
    status = "Stopped" if result.quit else "Done"
    console.print(
        f"{status}: {result.labeled} labeled, {result.skipped} skipped."
        " Run the same command again to resume."
    )


@label_app.command("edit")
def label_edit(
    job_id: Annotated[int | None, typer.Argument(help="Job id of the label to edit.")] = None,
    last: Annotated[
        bool, typer.Option("--last", help="Edit the most recently written label.")
    ] = False,
    unfreeze: Annotated[
        bool,
        typer.Option("--unfreeze", help="Allow editing a frozen label (needs --reason; logged)."),
    ] = False,
    reason: Annotated[
        str | None,
        typer.Option(help="Why a frozen label changes; written to docs/frozen/changes.log."),
    ] = None,
) -> None:
    """Change a label's category, root cause, evidence or confidence (Enter keeps each).

    Pressing s at the category replaces the label with a skip record, after a y/n
    confirmation; eval then no longer scores the job. A job whose newest record is a
    skip can be opened by its id (not with --last) and turned into a label: every field
    is asked for, as when labeling.

    A frozen label (see `label freeze`) is refused unless --unfreeze --reason is given;
    the change is then appended to docs/frozen/changes.log.
    """
    if (job_id is None) == (not last):
        console.print("[red]Give a job id or --last (not both).[/red]")
        raise typer.Exit(2)
    reason = (reason or "").strip() or None
    if unfreeze != (reason is not None):
        console.print('[red]--unfreeze and --reason "<text>" go together.[/red]')
        raise typer.Exit(2)
    settings = get_settings()
    data_dir = settings.data_dir
    labels_path = data_dir / LABELS_FILENAME
    try:
        stored = find_label(labels_path, None if last else job_id, include_skips=not last)
        freeze = frozen_in(load_freezes(settings.frozen_dir), stored.record["job_id"])
    except (LabelNotFoundError, FreezeError) as exc:
        console.print(Text(str(exc), style="red"))
        raise typer.Exit(1) from None
    if freeze is not None and not unfreeze:
        console.print(
            Text(
                f"Job {stored.record['job_id']} is frozen in {freeze.path}; refusing to edit"
                ' it. Override only with --unfreeze --reason "<why>" (logged in'
                f" {settings.frozen_dir / CHANGES_LOG}).",
                style="red",
            ),
            soft_wrap=True,
        )
        raise typer.Exit(1)
    if freeze is None and unfreeze:
        console.print("[dim]This label is not frozen; --unfreeze has no effect.[/dim]")
    try:
        outcome = edit_stored_label(labels_path, data_dir, stored)
    except QuitRequestedError:
        console.print("[yellow]Quit: label unchanged.[/yellow]")
        raise typer.Exit(0) from None
    if outcome == "missing_log":
        raise typer.Exit(1)
    if freeze is not None and reason is not None and outcome == "saved":
        new = current_records(labels_path)[stored.record["job_id"]]
        log = log_change(settings.frozen_dir, freeze, stored.record, new, reason, datetime.now(UTC))
        console.print(Text(f"Frozen label changed; logged in {log}.", style="yellow"))


EditOutcome = Literal["saved", "unchanged", "missing_log"]


def edit_stored_label(
    labels_path: Path, data_dir: Path, stored: StoredLabel, index: int = 1, total: int = 1
) -> EditOutcome:
    """Show the label's log and run the edit prompts; save only if something changed.

    Shows the log, the job header and the current label: never a model prediction or a
    hint. Raises QuitRequestedError on quit, leaving this label unchanged.
    """
    current = stored.label
    log_file = data_dir / current.log_path
    if not log_file.exists():
        console.print(f"[red]log missing:[/red] {log_file}; cannot show or check evidence lines.")
        return "missing_log"
    conn = open_db()
    try:
        candidate = candidate_for_label(conn, current)  # built from the label if pruned
    finally:
        conn.close()

    text = read_log(log_file)
    full = build_view(text)
    views = ViewToggle(console, full, build_focus_view(text, candidate.failed_steps))
    render_header(console, candidate, index, total)
    views.render()
    if current.category == SKIP_CATEGORY:
        return label_skipped(labels_path, stored, candidate, full.total_lines, views)
    console.print(
        f"[bold]Editing label for job {current.job_id}[/bold]"
        f" (labeled {current.labeled_at}). Enter keeps the current value."
    )
    changes = edit_one(console, typer.getchar, console.input, current, full.total_lines, views)
    if changes is None:
        return skip_stored_label(labels_path, stored)

    changed = [k for k, v in changes.items() if stored.record.get(k) != v]
    if not changed:
        console.print("No changes; label unchanged.")
        return "unchanged"
    record = {**stored.record, **changes, "edited_at": datetime.now(UTC).isoformat()}
    replace_label_line(labels_path, stored.line_index, record)
    console.print(f"Saved: changed {', '.join(changed)} for job {current.job_id}.")
    return "saved"


def skip_stored_label(labels_path: Path, stored: StoredLabel) -> EditOutcome:
    """Replace a label with a main labeler skip record, after a y/n confirmation.

    The skip keeps the job's identity and split and drops the cause, evidence,
    confidence and hint; eval no longer scores the job.
    """
    current = stored.label
    answer = read_key(
        console,
        typer.getchar,
        ["y", "n"],
        f"Replace the {current.category} label for job {current.job_id} with a skip? (y/n)",
    )
    if answer != "y":
        console.print("Label unchanged.")
        return "unchanged"
    skip = skip_record(
        current.job_id,
        current.repo,
        current.run_id,
        current.log_path,
        current.labeled_at,
        current.split or "",
        MAIN_ANNOTATOR,
        None,
    )
    record = {**asdict(skip), "split": current.split, "edited_at": datetime.now(UTC).isoformat()}
    replace_label_line(labels_path, stored.line_index, record)
    console.print(f"Saved: job {current.job_id} is now skipped (was {current.category}).")
    return "saved"


def label_skipped(
    labels_path: Path,
    stored: StoredLabel,
    candidate: Candidate,
    total_lines: int,
    views: ViewToggle,
) -> EditOutcome:
    """Replace a skip record with a label, asking every field as `cidoc label` does (no hint).

    Skipping again leaves the record unchanged.
    """
    current = stored.label
    console.print(
        f"[bold]Job {current.job_id} was skipped[/bold] ({current.labeled_at})."
        " Label it now, or press s to keep the skip."
    )
    now = datetime.now(UTC)
    label = label_one(
        console, typer.getchar, console.input, candidate, total_lines, now, views, None,
        current.split,
    )  # fmt: skip
    if label is None:
        console.print("Still skipped; record unchanged.")
        return "unchanged"
    record = {
        **stored.record,
        "category": label.category,
        "root_cause": label.root_cause,
        "evidence_lines": label.evidence_lines,
        "confidence": label.confidence,
        "hint": None,
        "hint_accepted": None,
        "annotator": None,  # a normal label now, no longer the main labeler's skip record
        "seconds": None,
        "edited_at": now.isoformat(),
    }
    replace_label_line(labels_path, stored.line_index, record)
    console.print(f"Saved: job {current.job_id} labeled {label.category} (was skipped).")
    return "saved"


@label_app.command("review")
def label_review(
    split: Annotated[
        str, typer.Option(help="Split to review. Only dev: test labels are never re-checked.")
    ] = DEV_SPLIT,
    category: Annotated[
        str | None,
        typer.Option(
            help="Comma-separated categories to review, e.g. other,ci_config (default: all)."
        ),
    ] = None,
) -> None:
    """Re-check dev labels one by one with the `label edit` flow (Enter keeps each value).

    Shows only the log and the current label, never a model prediction, so the
    review is decided from the log and the guideline alone.
    """
    if split != DEV_SPLIT:
        console.print(
            f"[red]Refusing to review the {split} split: only dev labels may be re-checked"
            " (test labels are reported as-is and never tuned on).[/red]"
        )
        raise typer.Exit(2)
    wanted = set(CATEGORIES)
    if category is not None:
        wanted = {c.strip() for c in category.split(",") if c.strip()}
        unknown = sorted(wanted - set(CATEGORIES))
        if unknown or not wanted:
            console.print(
                f"[red]Unknown categories {unknown}; choose from {', '.join(CATEGORIES)}.[/red]"
            )
            raise typer.Exit(2)
    data_dir = get_settings().data_dir
    labels_path = data_dir / LABELS_FILENAME
    picks = [
        label.job_id
        for label in newest_labels(load_labels(labels_path)).values()
        if label.split == DEV_SPLIT and label.category in wanted
    ]
    if not picks:
        console.print("No dev labels in those categories.")
        return
    console.print(
        f"Reviewing {len(picks)} dev labels. Decide from the log and the guideline only,"
        " and record the reason in the root cause. q stops; reviewed labels are kept."
    )
    try:
        freezes = load_freezes(get_settings().frozen_dir)
    except FreezeError as exc:
        console.print(Text(str(exc), style="red"))
        raise typer.Exit(1) from None
    counts = {"saved": 0, "unchanged": 0, "missing_log": 0, "frozen": 0}
    for index, job_id in enumerate(picks, start=1):
        frozen = frozen_in(freezes, job_id)
        if frozen is not None:
            console.print(f"[dim]job {job_id}: frozen in {frozen.path}, not reviewed.[/dim]")
            counts["frozen"] += 1
            continue
        # Looked up again each time, so the line index is current.
        stored = find_label(labels_path, job_id)
        try:
            counts[edit_stored_label(labels_path, data_dir, stored, index, len(picks))] += 1
        except QuitRequestedError:
            console.print(
                f"[yellow]Stopped at {index} of {len(picks)}: job {job_id} unchanged.[/yellow]"
            )
            break
    console.print(
        f"Reviewed: {counts['saved']} changed, {counts['unchanged']} kept,"
        f" {counts['missing_log']} skipped (log missing)"
        + (f", {counts['frozen']} frozen." if counts["frozen"] else ".")
    )


@label_app.command("freeze")
def label_freeze(
    split: Annotated[str, typer.Option(help="Split to freeze: dev, test1 or test2.")],
) -> None:
    """Freeze every current label in --split: `label edit` will refuse to change them.

    Writes docs/frozen/<split>_<date>.json (job ids, categories, evidence lines,
    confidence and record hashes; no log text or root causes) for committing to git.
    Labels added later can be frozen with another `label freeze`.
    """
    if split not in SPLITS:
        console.print(f"[red]--split must be one of {', '.join(SPLITS)}.[/red]")
        raise typer.Exit(2)
    settings = get_settings()
    labels_path = settings.data_dir / LABELS_FILENAME
    try:
        result = freeze_split(labels_path, settings.frozen_dir, split, datetime.now(UTC))
    except FreezeError as exc:
        console.print(Text(str(exc), style="red"))
        raise typer.Exit(1) from None
    if result.path is None:
        console.print(
            f"Nothing new to freeze in {split}: {result.already_frozen} labels already frozen."
        )
        return
    console.print(
        Text(
            f"Froze {result.frozen} {split} labels in {result.path}"
            f" ({result.already_frozen} were already frozen). Set hash {result.set_sha256}."
            f" Commit it: git add {result.path}",
        ),
        soft_wrap=True,
    )


@label_app.command("verify-frozen")
def label_verify_frozen() -> None:
    """Check labels.jsonl against every freeze file; exit 1 on any unlogged difference.

    Changes made with `label edit --unfreeze` are listed with their reason, not as errors.
    """
    settings = get_settings()
    try:
        result = verify_frozen(settings.data_dir / LABELS_FILENAME, settings.frozen_dir)
    except FreezeError as exc:
        console.print(Text(str(exc), style="red"))
        raise typer.Exit(1) from None
    if not result.freeze_files:
        console.print(f"No freeze files in {settings.frozen_dir}.")
        return
    for d in result.differences:
        where = d.freeze_file + (f" job {d.job_id}" if d.job_id is not None else "")
        if d.logged_reason is None:
            console.print(Text(f"DIFFERS {where}: {d.problem}", style="red"), soft_wrap=True)
        else:
            console.print(
                Text(f"unfrozen {where}: {d.problem} (reason: {d.logged_reason})", "yellow"),
                soft_wrap=True,
            )
    bad = len(result.unexplained)
    console.print(
        f"Checked {result.checked} frozen labels in {result.freeze_files} freeze files:"
        f" {bad} unlogged differences, {len(result.differences) - bad} logged changes."
    )
    if bad:
        raise typer.Exit(1)


@app.command("adjudicate")
def adjudicate(
    a: Annotated[
        Path | None,
        typer.Option("--a", help="Annotator A's labels (default: <data_dir>/labels.jsonl)."),
    ] = None,
    b: Annotated[
        Path | None,
        typer.Option("--b", help="Annotator B's labels, e.g. data/labels_<name>.jsonl."),
    ] = None,
    manifest: Annotated[
        Path | None,
        typer.Option("--manifest", help="The sample both labeled, e.g. data/sample_<name>.json."),
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option(
            "--out", help=f"Where adjudications go (default: <data_dir>/{ADJUDICATED_FILENAME})."
        ),
    ] = None,
) -> None:
    """Resolve the manifest jobs where two human annotators disagree or either skipped.

    Agreements are copied automatically (resolved_to "agreed"). For each other job, see
    the log and both answers, pick the final category, who was right (a, b, n new, s skip)
    and a one-line reason. Never shows model predictions or LLM labels; never writes
    labels.jsonl or either input file. Resumable.
    """
    data_dir = get_settings().data_dir
    a = a if a is not None else data_dir / LABELS_FILENAME
    if b is None or manifest is None:
        console.print("[red]Give --b (annotator B's labels) and --manifest.[/red]")
        raise typer.Exit(2)
    out_path = out if out is not None else data_dir / ADJUDICATED_FILENAME
    for path in (a, b):
        if not path.exists():
            console.print(f"[red]{path} does not exist.[/red]")
            raise typer.Exit(2)
    try:
        guard_adjudication_output(out_path, [a, b], data_dir)
        a_labels, b_labels = load_labels(a), load_labels(b)
        check_human_labels(a, a_labels)
        check_human_labels(b, b_labels)
    except (AdjudicationPathError, LLMLabelsError) as exc:
        console.print(Text(str(exc), style="red"))
        raise typer.Exit(2) from None
    job_ids = manifest_jobs_in_order(manifest)
    work = adjudication_plan(answers(a_labels), answers(b_labels), job_ids)
    if work.unanswered:
        console.print(
            f"[yellow]{len(work.unanswered)} manifest jobs are not answered by both and are"
            f" left out: {', '.join(map(str, work.unanswered))}[/yellow]"
        )
    done = {r["job_id"] for r in load_records(out_path)}
    now = datetime.now(UTC)
    copied = [p for p in work.agreed if p.job_id not in done]
    for pair in copied:
        append_record(out_path, [a, b], data_dir, agreed_record(pair, now))
    remaining = [p for p in work.disputed if p.job_id not in done]
    console.print(
        f"{len(work.pairs)} jobs answered by both: {len(work.agreed)} agreed"
        f" ({len(copied)} copied now), {len(work.disputed)} to adjudicate,"
        f" {len(work.disputed) - len(remaining)} done. Saving to {out_path}."
    )
    quit_early = False
    if remaining:
        console.print(
            "[dim]Only A's and B's answers are shown: no model prediction, hint or LLM label.[/dim]"
        )
        result = run_adjudication(
            console,
            remaining,
            data_dir,
            out_path,
            [a, b],
            open_db,
            getch=typer.getchar,
            ask=console.input,
            clock=lambda: datetime.now(UTC),
        )
        quit_early = result.quit
    counts = resolution_counts(load_records(out_path), [p.job_id for p in work.disputed])
    left = len(work.disputed) - sum(counts.values())
    summary = ", ".join(f"{name} {counts[name]}" for name in RESOLUTIONS)
    status = "Stopped" if quit_early else "Done"
    console.print(
        f"{status}: resolved to {summary}; {len(work.agreed)} agreed; {left} to go."
        + (" Run the same command again to resume." if left else "")
    )


def manifest_jobs_in_order(path: Path) -> list[int]:
    """The job ids of a sample manifest, in its order; exits 2 when missing or unreadable."""
    if not path.exists():
        console.print(f"[red]{path} does not exist.[/red]")
        raise typer.Exit(2)
    try:
        return list(load_manifest(path).job_ids)
    except ManifestError as exc:
        console.print(Text(str(exc), style="red"))
        raise typer.Exit(2) from None


@app.command("agreement")
def agreement(
    a: Annotated[
        Path | None,
        typer.Option("--a", help="First annotator's labels (default: <data_dir>/labels.jsonl)."),
    ] = None,
    b: Annotated[
        Path | None,
        typer.Option("--b", help="Second annotator's labels, e.g. labels_<name>.jsonl."),
    ] = None,
    files: Annotated[
        list[Path] | None,
        typer.Option(
            "--files",
            help="Several annotators: --files a.jsonl b.jsonl c.jsonl (or --files repeated).",
        ),
    ] = None,
    more: Annotated[
        list[Path] | None,
        typer.Argument(hidden=True, help="Further files after --files."),
    ] = None,
    main_file: Annotated[
        Path | None,
        typer.Option(
            "--main",
            help="With --files: the human file calibration is measured against"
            " (default: labels.jsonl if given, else the first file).",
        ),
    ] = None,
    manifest: Annotated[
        Path | None,
        typer.Option(
            "--manifest",
            help="With --files: compare only the jobs in this sample manifest"
            " (e.g. data/sample_<name>.json), in every pair.",
        ),
    ] = None,
    max_rows: Annotated[int, typer.Option(min=0, help="Max disagreements to list (0 = all).")] = 0,
) -> None:
    """Inter-annotator agreement.

    Two files (--a/--b): Cohen's kappa, raw and per-category agreement, confusions.
    Several (--files): pairwise kappa matrix, skip rates, self-consistency of repeats
    (Fleiss' kappa) and confidence calibration against the main file.
    """
    paths = [*(files or []), *(more or [])]
    if paths:
        if a is not None or b is not None:
            console.print("[red]Use --files or --a/--b, not both.[/red]")
            raise typer.Exit(2)
        multi_agreement(paths, main_file, max_rows or None, manifest)
        return
    for flag, given in (("--main", main_file), ("--manifest", manifest)):
        if given is not None:
            console.print(f"[red]{flag} applies to --files.[/red]")
            raise typer.Exit(2)
    if b is None:
        console.print("[red]Give --b, the second annotator's labels file (or --files).[/red]")
        raise typer.Exit(2)
    a = a if a is not None else get_settings().data_dir / LABELS_FILENAME
    for path in (a, b):
        if not path.exists():
            console.print(f"[red]{path} does not exist.[/red]")
            raise typer.Exit(2)
    b_labels = newest_labels(load_labels(b))
    result = compute_agreement(newest_labels(load_labels(a)), b_labels)
    render_agreement(console, result, str(a), str(b), max_rows or None)
    report_sample_progress(b, {lbl.job_id for lbl in load_labels(b)}, "B")


def report_sample_progress(labels_path: Path, labeled: set[int], who: str) -> None:
    """How many jobs of the annotator's sample manifest (if any) it has labeled."""
    manifest_path = manifest_for_labels(labels_path)
    if manifest_path is None or not manifest_path.exists():
        return
    try:
        manifest = load_manifest(manifest_path)
    except ManifestError as exc:
        console.print(f"[yellow]{exc}[/yellow]")
        return
    finished = sum(j in labeled for j in manifest.job_ids)
    total = len(manifest.job_ids)
    line = f"Sample progress: {finished} of {total} jobs in {manifest_path} labeled by {who}"
    if finished < total:
        line += f" ({total - finished} to go: rerun cidoc label --annotator {manifest.annotator})"
    console.print(line + ".")


def manifest_jobs(path: Path) -> frozenset[int]:
    """The job ids of a sample manifest; exits 2 when it is missing or unreadable."""
    return frozenset(manifest_jobs_in_order(path))


def multi_agreement(
    paths: list[Path],
    main_file: Path | None,
    max_rows: int | None,
    manifest: Path | None = None,
) -> None:
    if len(paths) < 2:
        console.print("[red]--files needs at least two label files.[/red]")
        raise typer.Exit(2)
    if len({p.resolve() for p in paths}) < len(paths):
        console.print("[red]--files lists the same file twice.[/red]")
        raise typer.Exit(2)
    for path in paths:
        if not path.exists():
            console.print(f"[red]{path} does not exist.[/red]")
            raise typer.Exit(2)
    if main_file is None:
        main_file = next((p for p in paths if p.name == LABELS_FILENAME), paths[0])
    elif main_file.resolve() not in {p.resolve() for p in paths}:
        console.print(f"[red]--main {main_file} is not one of --files.[/red]")
        raise typer.Exit(2)
    jobs = manifest_jobs(manifest) if manifest is not None else None

    loaded: list[AnnotatorFile] = []
    main_name = ""
    taken: set[str] = set()
    for path in paths:
        name = annotator_name(path.name)
        if name in taken:  # same file name in two directories
            name = f"{name}#{len(loaded) + 1}"
        taken.add(name)
        loaded.append(build_annotator(name, str(path), load_labels(path)))
        if path.resolve() == main_file.resolve():
            main_name = name
    result = compute_multi_agreement(loaded, main_name, jobs)
    if jobs is not None:
        console.print(f"Restricted every pair to the {len(jobs)} jobs in {manifest}.")
    render_multi_agreement(console, result, max_rows)
    if jobs is not None:
        for pair in result.pairs:
            console.print(
                f"{pair.a} vs {pair.b}: {pair.agreement.n} of {len(jobs)} manifest jobs compared"
                f" ({pair.shared} answered by both, {pair.skipped} skipped by either)."
            )
    for path, annotator_file in zip(paths, loaded, strict=True):
        report_sample_progress(path, set(annotator_file.primary), annotator_file.name)


def context_length_hint(prompt_tokens: int) -> int:
    """A context size for a prompt of ~`prompt_tokens`: 30% headroom for tokenizer
    differences and the answer, rounded up to a power of two (as context sizes usually are)."""
    size = 2048
    while size < prompt_tokens * 1.3:
        size *= 2
    return size


def purge_annotator(data_dir: Path, annotator: str, model: str, yes: bool) -> None:
    """Show what --purge would delete, confirm, delete. Never labels.jsonl or other files."""
    try:
        plan: PurgePlan = plan_purge(data_dir, annotator, model)
    except ProtectedPathError as exc:
        console.print(Text(str(exc), style="red"))
        raise typer.Exit(2) from None
    if plan.empty:
        console.print(f"Nothing to purge for {annotator}.")
        return
    console.print(f"--purge {annotator} deletes:")
    if plan.label_file is not None:
        console.print(Text(f"  {plan.label_file} ({plan.labels} labels)"), soft_wrap=True)
    cache_dir = data_dir / CACHE_DIRNAME
    console.print(Text(f"  {len(plan.cache_files)} cached answers in {cache_dir}"), soft_wrap=True)
    console.print(f"  prompt versions: {', '.join(plan.prompt_versions)}")
    if not yes and not typer.confirm("Delete these files?", default=False):
        console.print("Nothing deleted.")
        raise typer.Exit(1)
    try:
        purge(plan, data_dir)
    except ProtectedPathError as exc:  # the file changed since it was listed
        console.print(Text(str(exc), style="red"))
        raise typer.Exit(2) from None
    console.print(f"Purged {annotator}.")


@app.command("annotate-llm")
def annotate_llm(
    provider: Annotated[
        str, typer.Option(help=f"LLM provider: {' or '.join(PROVIDERS)} (OpenAI-compatible).")
    ],
    model: Annotated[
        str | None,
        typer.Option(help="Model name (required for oai; gemini default: CIDOC_MODEL)."),
    ] = None,
    split: Annotated[
        str, typer.Option(help="Split of the human-labeled jobs to annotate: dev, test1, test2.")
    ] = TEST2_SPLIT,
    manifest: Annotated[
        Path | None,
        typer.Option(help="A human annotator's sample_<name>.json: label exactly those jobs."),
    ] = None,
    all_jobs: Annotated[
        bool, typer.Option("--all", help="Label every human-labeled job in --split.")
    ] = False,
    repeats: Annotated[
        int, typer.Option(min=1, help="Runs per job for self-consistency; repeat 0 is primary.")
    ] = 1,
    max_cost: Annotated[
        float | None,
        typer.Option(min=0, help="Stop before spending more than this many USD."),
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Estimate calls, tokens and cost; call no model.")
    ] = False,
    allow_same_model: Annotated[
        bool,
        typer.Option(
            "--allow-same-model",
            help="Allow gemini with the analyzer's default model (weakens independence).",
        ),
    ] = False,
    with_fix: Annotated[
        bool,
        typer.Option(
            "--with-fix", help="Ablation only: add the fix commit's changed files to the prompt."
        ),
    ] = False,
    token_budget: Annotated[
        int, typer.Option(min=500, help="Estimated tokens of log excerpt per job.")
    ] = ANNOTATOR_TOKEN_BUDGET,
    retry_invalid: Annotated[
        bool,
        typer.Option(
            "--retry-invalid",
            help="Ask again for jobs whose cached answer failed validation (costs calls).",
        ),
    ] = False,
    purge_run: Annotated[
        bool,
        typer.Option(
            "--purge",
            help="Delete this annotator's output file and cached answers (all prompt"
            " versions), after confirmation. Calls no model.",
        ),
    ] = False,
    yes: Annotated[bool, typer.Option("--yes", help="Do not ask before --purge.")] = False,
) -> None:
    """LLM annotator experiment: label human-labeled jobs blind, for agreement only.

    Writes data/labels_llm-<provider>-<model>.jsonl, never data/labels.jsonl; its labels
    are never ground truth. Resumable: written (job, repeat) pairs are skipped and cached
    answers cost nothing. Exit code 1 if anything was not labeled.
    """
    settings = get_settings()
    data_dir = settings.data_dir
    if provider not in PROVIDERS:
        console.print(f"[red]--provider must be one of {', '.join(PROVIDERS)}.[/red]")
        raise typer.Exit(2)
    if provider == "oai" and not model:
        console.print("[red]--provider oai needs --model.[/red]")
        raise typer.Exit(2)
    name = model or settings.cidoc_model
    if purge_run:
        if manifest is not None or all_jobs or dry_run:
            console.print("[red]--purge takes only --provider and --model (and --yes).[/red]")
            raise typer.Exit(2)
        purge_annotator(data_dir, llm_annotator_name(provider, name), name, yes)
        return
    if split not in SPLITS:
        console.print(f"[red]--split must be one of {', '.join(SPLITS)}.[/red]")
        raise typer.Exit(2)
    if (manifest is None) == (not all_jobs):
        console.print("[red]Give --manifest <file> or --all (not both).[/red]")
        raise typer.Exit(2)
    family = model_family(name)
    if name == settings.cidoc_model:
        same = (
            f"{name} is the analyzer's default model (CIDOC_MODEL): the same model"
            " labeling and being scored weakens the independence of the annotation."
        )
        if not allow_same_model:
            console.print(f"[red]Refusing: {same} Use another model, or --allow-same-model.")
            raise typer.Exit(2)
        console.print(f"[yellow]Warning: {same}[/yellow]")
    elif family == ANALYZER_FAMILY:
        console.print(
            f"[yellow]Warning: {name} is a {family} model, the same family as the analyzer"
            f" ({settings.cidoc_model}): this weakens the independence of the annotation."
            " Prefer a different model family.[/yellow]"
        )

    annotator = llm_annotator_name(provider, name)
    out_path = data_dir / annotator_filename(annotator)
    try:
        guard_output_path(out_path, data_dir)
        prompt = load_annotator_prompt(token_budget, with_fix)
    except (ProtectedPathError, GuidelineError) as exc:
        console.print(Text(str(exc), style="red"))
        raise typer.Exit(2) from None

    primary = newest_labels(load_labels(data_dir / LABELS_FILENAME))  # read only: job ids
    if manifest is not None:
        try:
            saved = load_manifest(manifest)
        except (OSError, ManifestError) as exc:
            console.print(Text(f"cannot read manifest: {exc}", style="red"))
            raise typer.Exit(2) from None
        if saved.split != split:
            console.print(
                f"[red]{manifest} samples the {saved.split} split, not --split {split}.[/red]"
            )
            raise typer.Exit(2)
        job_ids = saved.job_ids
    else:
        job_ids = [j for j, lbl in sorted(primary.items()) if lbl.split == split]
    unlabeled = [j for j in job_ids if j not in primary]
    if unlabeled:
        console.print(
            f"[yellow]{len(unlabeled)} jobs have no human label and are skipped:[/yellow]"
            f" {', '.join(map(str, unlabeled))}"
        )

    tasks: list[AnnotationTask] = []
    missing_logs: list[int] = []
    github = open_github() if with_fix and not dry_run else None
    conn = open_db()
    try:
        for job_id in (j for j in job_ids if j in primary):
            label = primary[job_id]
            log_file = data_dir / label.log_path
            if not log_file.exists():
                missing_logs.append(job_id)
                continue
            fix: FixSummary | None = None
            if github is not None:
                fix = fetch_fix_summary(github, label.repo, *load_fix_shas(conn, job_id))
            tasks.append(
                AnnotationTask(
                    candidate_for_label(conn, label), label.split, read_log(log_file), fix
                )
            )
    finally:
        conn.close()
    if missing_logs:
        console.print(
            f"[yellow]{len(missing_logs)} jobs have no stored log and are skipped:[/yellow]"
            f" {', '.join(map(str, missing_logs))}"
        )
    if not tasks:
        console.print(f"[red]No jobs to annotate in the {split} split.[/red]")
        raise typer.Exit(1)

    cache = AnnotationCache.in_data_dir(data_dir)
    price = settings.price_for(name)
    rpm = settings.cidoc_oai_rpm if provider == "oai" else settings.cidoc_rpm
    console.print(
        f"Annotator {annotator} ({family} family): {len(tasks)} jobs x {repeats} repeats, prompt"
        f" {prompt.version}{' (with fix summary)' if with_fix else ''}. Output: {out_path}"
    )
    try:
        if dry_run:
            plan = plan_annotation(
                prompt, cache, name, out_path, data_dir, tasks, repeats, retry_invalid
            )
            estimate = estimate_run(plan.calls, plan.cached, price, rpm)
            render_estimate(console, name, estimate, rpm, plan.calls, price, max_cost)
            notes = [f"Already in {out_path.name}: {plan.already_done} (job, repeat) pairs."]
            if with_fix:
                notes.append("The dry run does not fetch fix summaries; they add a few tokens.")
            for note in notes:
                console.print(Text(note, style="dim"))
            return
        if max_cost is not None and price is None:
            console.print(
                Text(f"--max-cost needs a price for {name}: set CIDOC_PRICES (0 for local).", "red")
            )
            raise typer.Exit(2)
        try:
            llm = create_provider(settings, name, provider="oai" if provider == "oai" else "gemini")
        except (MissingGeminiKeyError, MissingOAIBaseUrlError, ValueError) as exc:
            console.print(Text(str(exc), style="red"))
            raise typer.Exit(2) from None
        guard = CostGuard(max_cost, price) if max_cost is not None and price else None
        ctx = RunContext(
            provider=llm,
            prompt=prompt,
            cache=cache,
            annotator=annotator,
            out_path=out_path,
            data_dir=data_dir,
            clock=lambda: datetime.now(UTC),
            guard=guard,
            retry_invalid=retry_invalid,
        )

        def progress(task: AnnotationTask, repeat: int, outcome: str) -> None:
            console.print(Text(f"job {task.candidate.job_id} #{repeat}: {outcome}"), soft_wrap=True)

        try:
            summary = run_annotation(ctx, tasks, repeats, progress)
        except (BudgetExceededError, UsageLimitError) as exc:
            console.print(Text(f"Stopped: {exc}. Labels so far are kept.", style="yellow"))
            raise typer.Exit(1) from None
        except ContextCapError as exc:
            context = context_length_hint(exc.max_expected)
            console.print(
                Text(
                    f"Stopped: {exc}: {exc.calls} calls were counted at {exc.cap} prompt tokens"
                    " although their prompts differ in size, so the server cuts every prompt"
                    f" (largest prompt ~{exc.max_expected} tokens). Every answer from this"
                    " server is suspect. Restart Ollama with a larger context window (e.g."
                    f" OLLAMA_CONTEXT_LENGTH={context} ollama serve) or lower --token-budget"
                    f" (now {token_budget}), discard this run with"
                    f" `cidoc annotate-llm --provider {provider} --model {name} --purge`,"
                    " and run again.",
                    style="red",
                ),
                soft_wrap=True,
            )
            raise typer.Exit(1) from None
    except MixedPromptVersionError as exc:
        console.print(Text(str(exc), style="red"))
        raise typer.Exit(2) from None
    except KeyboardInterrupt:
        console.print("[yellow]Interrupted; labels so far are kept. Rerun to resume.[/yellow]")
        raise typer.Exit(130) from None

    api_errors = sum(f.api_error for f in summary.failures)
    invalid = len(summary.failures) - api_errors
    spent = f", ${guard.spent:.6f} spent" if guard is not None else ""
    console.print(
        f"Done: {summary.labeled} labeled ({summary.cached} from cache), {summary.calls} calls,"
        f" {summary.already_done} already done, {invalid} invalid answers,"
        f" {api_errors} API errors{spent}."
    )
    if summary.truncated:
        context = context_length_hint(summary.truncated_max_expected)
        console.print(
            f"[yellow]{summary.truncated} answers were rejected: the server cut the prompt to"
            f" fit its context window (largest prompt ~{summary.truncated_max_expected}"
            " tokens). Start Ollama with OLLAMA_CONTEXT_LENGTH large enough (e.g."
            f" OLLAMA_CONTEXT_LENGTH={context} ollama serve), or lower --token-budget"
            f" (now {token_budget}). These answers were not cached; rerun to retry them.[/yellow]"
        )
    console.print(f"Compare: cidoc agreement --b {out_path}")
    if summary.failures:
        raise typer.Exit(1)
