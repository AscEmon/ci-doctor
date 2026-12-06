"""Render log views for a human labeler, and annotator agreement, in the terminal."""

from rich.console import Console
from rich.table import Table
from rich.text import Text

from cidoc.labeling.agreement import Agreement
from cidoc.labeling.labels import CATEGORY_KEYS, CONFIDENCE_LEVELS
from cidoc.labeling.multi_agreement import MultiAgreement
from cidoc.logview import FocusView, LogView, NumberedLine

KEY_OF = {category: key for key, category in CATEGORY_KEYS.items()}
ROOT_CAUSE_CHARS = 160


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def _short(text: str) -> str:
    return text if len(text) <= ROOT_CAUSE_CHARS else text[: ROOT_CAUSE_CHARS - 1] + "…"


def render_agreement(
    console: Console, result: Agreement, a_name: str, b_name: str, max_rows: int | None = None
) -> None:
    """Headline numbers, per-category agreement, A x B confusion matrix, disagreements."""
    headline = Table(title="annotator agreement", title_justify="left", show_header=False)
    headline.add_column(style="bold")
    headline.add_column()
    kappa = "— (undefined)" if result.kappa is None else f"{result.kappa:.3f}"
    for name, value in (
        ("A", a_name),
        ("B", b_name),
        ("jobs in both", str(result.n)),
        ("only in A / only in B", f"{result.only_a} / {result.only_b}"),
        ("raw agreement", f"{_pct(result.raw)} ({result.agreed}/{result.n})"),
        ("chance agreement", _pct(result.expected)),
        ("Cohen's kappa", kappa),
    ):
        headline.add_row(name, Text(value))
    console.print(headline)
    if result.n == 0:
        console.print("No job is labeled in both files.")
        return

    per = Table(title="per category (specific agreement = 2·both / (A + B))", title_justify="left")
    for column in ("key", "category", "A", "B", "both", "agreement"):
        per.add_column(column, justify="left" if column in ("key", "category") else "right")
    for category, stats in result.per_category.items():
        per.add_row(
            KEY_OF.get(category, "?"),
            category,
            str(stats.a_count),
            str(stats.b_count),
            str(stats.both),
            _pct(stats.specific_agreement),
        )
    console.print(per)

    used = list(result.per_category)
    matrix = Table(title="confusion (rows: A, columns: B, by key)", title_justify="left")
    matrix.add_column("A \\ B")
    for category in used:
        matrix.add_column(KEY_OF.get(category, "?"), justify="right")
    for row_category in used:
        row = result.confusion.get(row_category, {})
        cells = []
        for col_category in used:
            count = row.get(col_category, 0)
            style = "bold" if row_category == col_category else ("red" if count else "dim")
            cells.append(Text(str(count) if count else "·", style=style))
        matrix.add_row(f"{KEY_OF.get(row_category, '?')} {row_category}", *cells)
    console.print(matrix)

    if not result.disagreements:
        console.print("No disagreements.")
        return
    shown = result.disagreements[:max_rows] if max_rows else result.disagreements
    more = len(result.disagreements) - len(shown)
    count = len(result.disagreements)
    title = (
        f"{count} disagreement"
        + ("" if count == 1 else "s")
        + (f" (first {len(shown)})" if more else "")
    )
    console.print(Text(title, style="bold"))
    for d in shown:
        console.print(Text(f"job {d.job_id}  {d.repo}", style="bold"), soft_wrap=True)
        for side, lbl in (("A", d.a), ("B", d.b)):
            line = Text(f"  {side}: ", style="bold")
            line.append(f"{lbl.category} (confidence {lbl.confidence})", style="cyan")
            line.append(f"  {_short(lbl.root_cause)}")
            console.print(line, soft_wrap=True)


def _render_lines(console: Console, lines: list[NumberedLine], view: LogView) -> None:
    # Same gutter width everywhere so snippets and tail line up.
    width = len(str(view.total_lines))
    for number, line in lines:
        # Text, not markup: log content must never be interpreted as rich tags.
        row = Text(f"{number:>{width}} │ ", style="dim")
        row.append(line, style="bold red" if number in view.marker_lines else "")
        console.print(row, overflow="fold", highlight=False)


def render_view(console: Console, view: LogView) -> None:
    if view.snippets:
        console.rule("error markers before the tail", style="red")
        for i, snippet in enumerate(view.snippets):
            if i:
                console.print(Text("   ⋯", style="dim"))
            _render_lines(console, snippet, view)
        if view.omitted_snippets:
            console.print(Text(f"   ({view.omitted_snippets} more snippets omitted)", style="dim"))
    console.rule(f"last {len(view.tail)} of {view.total_lines} lines")
    _render_lines(console, view.tail, view)


def render_focus_view(console: Console, view: FocusView) -> None:
    title = "; ".join(view.failed_titles) or "lines before errors"
    console.rule(f"failed step focus: {title}", style="red")
    width = len(str(view.total_lines))
    for n, block in enumerate(view.blocks):
        if n:
            gap = block[0][0] - view.blocks[n - 1][-1][0] - 1
            console.print(Text(f"   ⋯ {gap} lines", style="dim"))
        for number, line in block:
            row = Text(f"{number:>{width}} │ ", style="dim")
            row.append(line, style="bold red" if number in view.marker_lines else "")
            console.print(row, overflow="fold", highlight=False)
    note = f"{view.total_lines} lines total"
    if view.hidden_after_cleanup:
        note += f"; {view.hidden_after_cleanup} after 'Post job cleanup.' hidden"
    console.print(Text(f"   ({note}; press f for the full view)", style="dim"))


def _kappa(value: float | None) -> str:
    return "—" if value is None else f"{value:.3f}"


def render_multi_agreement(
    console: Console, result: MultiAgreement, max_rows: int | None = None
) -> None:
    """Annotators, pairwise kappa matrix, pair details, self-consistency, calibration,
    then the disagreements of each pair."""
    names = [a.name for a in result.annotators]

    people = Table(title="annotators", title_justify="left")
    for column in ("annotator", "file", "family", "answered", "skips", "skip rate"):
        people.add_column(
            column,
            justify="right" if column in ("answered", "skips", "skip rate") else "left",
            overflow="fold",
        )
    for a in result.annotators:
        name = f"{a.name} (main)" if a.name == result.main else a.name
        people.add_row(
            name, a.path, a.model_family or "—", str(a.answered), str(a.skips), _pct(a.skip_rate)
        )
    console.print(people)

    matrix = Table(
        title="pairwise Cohen's kappa (raw agreement), skips excluded", title_justify="left"
    )
    matrix.add_column("")
    for name in names:
        matrix.add_column(name, justify="right", overflow="fold")
    for row in names:
        cells = []
        for col in names:
            pair = result.pair(row, col) if row != col else None
            if pair is None:
                cells.append(Text("·", style="dim"))
            else:
                cells.append(Text(f"{_kappa(pair.agreement.kappa)} ({_pct(pair.agreement.raw)})"))
        matrix.add_row(row, *cells)
    console.print(matrix)

    title = "pairs" if result.jobs is None else f"pairs, within the {result.jobs} manifest jobs"
    pairs = Table(title=title, title_justify="left")
    for column in ("A", "B", "both answered", "skipped by either", "compared", "raw", "kappa"):
        pairs.add_column(column, justify="left" if column in ("A", "B") else "right")
    for p in result.pairs:
        pairs.add_row(
            p.a,
            p.b,
            str(p.shared),
            str(p.skipped),
            str(p.agreement.n),
            _pct(p.agreement.raw),
            _kappa(p.agreement.kappa),
        )
    console.print(pairs)

    consistent = [(a.name, a.consistency) for a in result.annotators if a.consistency]
    if consistent:
        table = Table(title="self-consistency across repeats", title_justify="left")
        for column in ("annotator", "repeats", "jobs", "all repeats agree", "Fleiss' kappa"):
            table.add_column(column, justify="left" if column == "annotator" else "right")
        for name, c in consistent:
            table.add_row(
                name,
                str(c.repeats),
                str(c.items),
                f"{_pct(c.all_agree_rate)} ({c.all_agree}/{c.items})",
                _kappa(c.fleiss_kappa),
            )
        console.print(table)

    calibrated = [(a.name, a.calibration) for a in result.annotators if a.calibration]
    if calibrated:
        table = Table(
            title=f"confidence calibration: agreement with {result.main}", title_justify="left"
        )
        table.add_column("annotator")
        for level in CONFIDENCE_LEVELS:
            table.add_column(f"confidence {level}", justify="right")
        for name, buckets in calibrated:
            table.add_row(
                name,
                *(
                    f"{_pct(b.rate)} ({b.agreed}/{b.n})"
                    for b in (buckets[level] for level in CONFIDENCE_LEVELS)
                ),
            )
        console.print(table)

    for p in result.pairs:
        found = p.agreement.disagreements
        if not found:
            continue
        shown = found[:max_rows] if max_rows else found
        more = f" (first {len(shown)})" if len(shown) < len(found) else ""
        noun = "disagreement" if len(found) == 1 else "disagreements"
        console.print(Text(f"{p.a} vs {p.b}: {len(found)} {noun}{more}", style="bold"))
        for d in shown:
            line = Text(f"  job {d.job_id}  ", style="bold")
            line.append(f"{p.a}: {d.a.category} ({d.a.confidence})", style="cyan")
            line.append("  ")
            line.append(f"{p.b}: {d.b.category} ({d.b.confidence})", style="magenta")
            console.print(line, soft_wrap=True)
