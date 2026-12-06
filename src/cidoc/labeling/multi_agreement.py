"""Agreement across several annotators (humans and LLMs). Pure functions, no I/O.

- Pairwise: for each pair, the jobs both labeled. Jobs either side answered "skip" are
  left out of that pair's kappa and counted separately.
- Skip rate per annotator: its "skip" answers over the jobs it answered. A human skip
  in `cidoc label` writes nothing, so human files have no skips here.
- Self-consistency (files with --repeats): share of jobs where every repeat gave the same
  category ("skip" included), and Fleiss' kappa across the repeats.
- Calibration: per stated confidence 1-3, how often the annotator agrees with the main
  (human) file, over jobs neither skipped.
- Job filter (--manifest): every annotator, so every pair and statistic, is first
  restricted to the manifest's jobs.
"""

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from itertools import combinations

from cidoc.annotator.schema import SKIP
from cidoc.labeling.agreement import Agreement, compute_agreement
from cidoc.labeling.labels import CATEGORIES, CONFIDENCE_LEVELS, LABELS_FILENAME, Label

ANSWERS = frozenset((*CATEGORIES, SKIP))


@dataclass(frozen=True)
class AnnotatorFile:
    name: str
    path: str
    primary: dict[int, Label]
    """Newest repeat-0 (or human) answer per job, "skip" included, in file order."""
    repeats: dict[int, dict[int, str]]
    """job -> repeat -> category, for files written with --repeats."""
    model_family: str | None = None


def annotator_name(path_name: str) -> str:
    """labels.jsonl -> "human"; labels_<name>.jsonl -> <name>; anything else -> its stem."""
    if path_name == LABELS_FILENAME:
        return "human"
    stem = path_name.removesuffix(".jsonl")
    return stem.removeprefix("labels_") if stem.startswith("labels_") else stem


def build_annotator(name: str, path: str, labels: Sequence[Label]) -> AnnotatorFile:
    primary: dict[int, Label] = {}
    repeats: dict[int, dict[int, str]] = defaultdict(dict)
    families = {lbl.model_family for lbl in labels if lbl.model_family}
    for label in labels:
        if label.category not in ANSWERS:
            continue
        if label.repeat is not None:
            repeats[label.job_id][label.repeat] = label.category
        if label.repeat in (None, 0):
            primary.pop(label.job_id, None)  # keep file order of the newest
            primary[label.job_id] = label
    return AnnotatorFile(
        name=name,
        path=path,
        primary=primary,
        repeats={job: reps for job, reps in repeats.items() if len(reps) > 1},
        model_family=", ".join(sorted(families)) or None,
    )


@dataclass(frozen=True)
class PairAgreement:
    a: str
    b: str
    shared: int
    """Jobs both answered."""
    skipped: int
    """Of those, jobs either side skipped: left out of `agreement`."""
    agreement: Agreement
    """Over the shared jobs neither skipped."""


@dataclass(frozen=True)
class SelfConsistency:
    repeats: int
    items: int
    """Jobs with every repeat present."""
    all_agree: int
    fleiss_kappa: float | None

    @property
    def all_agree_rate(self) -> float | None:
        return self.all_agree / self.items if self.items else None


@dataclass(frozen=True)
class CalibrationBucket:
    n: int
    agreed: int

    @property
    def rate(self) -> float | None:
        return self.agreed / self.n if self.n else None


@dataclass(frozen=True)
class AnnotatorStats:
    name: str
    path: str
    answered: int
    skips: int
    model_family: str | None
    consistency: SelfConsistency | None
    calibration: dict[int, CalibrationBucket] | None
    """Confidence level -> agreement with the main file; None for the main file itself."""

    @property
    def skip_rate(self) -> float | None:
        return self.skips / self.answered if self.answered else None


@dataclass(frozen=True)
class MultiAgreement:
    main: str
    annotators: list[AnnotatorStats]
    pairs: list[PairAgreement] = field(default_factory=list)
    jobs: int | None = None
    """Size of the job set everything was restricted to, or None without a filter."""

    def pair(self, a: str, b: str) -> PairAgreement | None:
        return next((p for p in self.pairs if {p.a, p.b} == {a, b}), None)


def fleiss_kappa(ratings: Sequence[Sequence[str]]) -> float | None:
    """Fleiss' kappa for items each rated by the same number (>= 2) of raters.

    None when there are no items or chance agreement is 1 (one category throughout).
    """
    if not ratings:
        return None
    n = len(ratings[0])
    if n < 2 or any(len(r) != n for r in ratings):
        raise ValueError("every item needs the same number (>= 2) of ratings")
    items = len(ratings)
    totals: Counter[str] = Counter()
    p_items = []
    for rating in ratings:
        counts = Counter(rating)
        totals.update(counts)
        p_items.append((sum(c * c for c in counts.values()) - n) / (n * (n - 1)))
    observed = sum(p_items) / items
    expected = sum((total / (items * n)) ** 2 for total in totals.values())
    if expected >= 1:
        return None
    return (observed - expected) / (1 - expected)


def self_consistency(repeats: dict[int, dict[int, str]]) -> SelfConsistency | None:
    if not repeats:
        return None
    count = max(len(r) for r in repeats.values())
    full = [
        [reps[i] for i in range(count)]
        for reps in repeats.values()
        if all(i in reps for i in range(count))
    ]
    return SelfConsistency(
        repeats=count,
        items=len(full),
        all_agree=sum(len(set(r)) == 1 for r in full),
        fleiss_kappa=fleiss_kappa(full),
    )


def restrict(annotator: AnnotatorFile, jobs: frozenset[int]) -> AnnotatorFile:
    """The same annotator with only the given jobs, answers and repeats alike."""
    return replace(
        annotator,
        primary={j: lbl for j, lbl in annotator.primary.items() if j in jobs},
        repeats={j: reps for j, reps in annotator.repeats.items() if j in jobs},
    )


def _answered(primary: dict[int, Label]) -> dict[int, Label]:
    return {j: lbl for j, lbl in primary.items() if lbl.category != SKIP}


def pair_agreement(a: AnnotatorFile, b: AnnotatorFile) -> PairAgreement:
    shared = [j for j in a.primary if j in b.primary]
    skipped = {j for j in shared if SKIP in (a.primary[j].category, b.primary[j].category)}
    kept = [j for j in shared if j not in skipped]
    return PairAgreement(
        a=a.name,
        b=b.name,
        shared=len(shared),
        skipped=len(skipped),
        agreement=compute_agreement(
            {j: a.primary[j] for j in kept}, {j: b.primary[j] for j in kept}
        ),
    )


def calibration(annotator: AnnotatorFile, main: AnnotatorFile) -> dict[int, CalibrationBucket]:
    gold = _answered(main.primary)
    buckets: dict[int, list[bool]] = {level: [] for level in CONFIDENCE_LEVELS}
    for job, label in _answered(annotator.primary).items():
        if job in gold and label.confidence in buckets:
            buckets[label.confidence].append(label.category == gold[job].category)
    return {level: CalibrationBucket(len(hits), sum(hits)) for level, hits in buckets.items()}


def compute_multi_agreement(
    files: Sequence[AnnotatorFile], main: str, jobs: frozenset[int] | None = None
) -> MultiAgreement:
    """Pairwise agreement for every pair, plus per-annotator skips, consistency, calibration.

    With `jobs`, every annotator is first restricted to those jobs.
    """
    if jobs is not None:
        files = [restrict(f, jobs) for f in files]
    by_name = {f.name: f for f in files}
    main_file = by_name[main]
    stats = [
        AnnotatorStats(
            name=f.name,
            path=f.path,
            answered=len(f.primary),
            skips=sum(lbl.category == SKIP for lbl in f.primary.values()),
            model_family=f.model_family,
            consistency=self_consistency(f.repeats),
            calibration=None if f.name == main else calibration(f, main_file),
        )
        for f in files
    ]
    pairs = [pair_agreement(a, b) for a, b in combinations(files, 2)]
    return MultiAgreement(
        main=main,
        annotators=stats,
        pairs=pairs,
        jobs=None if jobs is None else len(jobs),
    )
