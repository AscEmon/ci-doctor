"""Inter-annotator agreement between two label files. Pure functions, no I/O.

Each file is reduced to its newest label per job (skips ignored, as everywhere else) and
only jobs labeled in both are compared.
"""

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

from cidoc.labeling.labels import CATEGORIES, Label


@dataclass(frozen=True)
class Disagreement:
    job_id: int
    repo: str
    a: Label
    b: Label


@dataclass(frozen=True)
class CategoryAgreement:
    a_count: int
    """Items annotator A put in this category."""
    b_count: int
    both: int
    """Items both put in this category."""

    @property
    def specific_agreement(self) -> float | None:
        """Positive specific agreement 2*both / (a + b); None if neither used it."""
        total = self.a_count + self.b_count
        return 2 * self.both / total if total else None


@dataclass(frozen=True)
class Agreement:
    n: int
    """Jobs labeled by both annotators."""
    only_a: int
    only_b: int
    agreed: int
    raw: float | None
    """Observed agreement agreed / n; None when n is 0."""
    expected: float | None
    """Chance agreement from the two annotators' category marginals."""
    kappa: float | None
    """Cohen's kappa; None when n is 0 or chance agreement is 1 (both used one category)."""
    per_category: dict[str, CategoryAgreement]
    """Categories either annotator used, in taxonomy order."""
    confusion: dict[str, dict[str, int]]
    """confusion[a_category][b_category] = count."""
    disagreements: list[Disagreement]


def cohen_kappa(pairs: list[tuple[str, str]]) -> tuple[float | None, float | None, float | None]:
    """(observed, expected, kappa) for paired categorical ratings.

    kappa = (po - pe) / (1 - pe); None when there are no pairs or pe == 1.
    """
    n = len(pairs)
    if n == 0:
        return None, None, None
    observed = sum(a == b for a, b in pairs) / n
    a_counts = Counter(a for a, _ in pairs)
    b_counts = Counter(b for _, b in pairs)
    expected = sum(a_counts[c] * b_counts[c] for c in a_counts) / (n * n)
    if expected >= 1:
        return observed, expected, None
    return observed, expected, (observed - expected) / (1 - expected)


def _order(categories: set[str]) -> list[str]:
    known = [c for c in CATEGORIES if c in categories]
    return known + sorted(categories - set(CATEGORIES))


def compute_agreement(a: Mapping[int, Label], b: Mapping[int, Label]) -> Agreement:
    """Agreement between two {job_id: newest label} maps, over the jobs in both."""
    shared = [job_id for job_id in a if job_id in b]  # A's order
    pairs = [(a[j].category, b[j].category) for j in shared]
    observed, expected, kappa = cohen_kappa(pairs)

    used = _order({c for pair in pairs for c in pair})
    a_counts = Counter(x for x, _ in pairs)
    b_counts = Counter(y for _, y in pairs)
    both = Counter(x for x, y in pairs if x == y)
    per_category = {c: CategoryAgreement(a_counts[c], b_counts[c], both[c]) for c in used}

    confusion: dict[str, dict[str, int]] = {}
    for x, y in pairs:
        row = confusion.setdefault(x, {})
        row[y] = row.get(y, 0) + 1

    return Agreement(
        n=len(shared),
        only_a=sum(j not in b for j in a),
        only_b=sum(j not in a for j in b),
        agreed=sum(x == y for x, y in pairs),
        raw=observed,
        expected=expected,
        kappa=kappa,
        per_category=per_category,
        confusion=confusion,
        disagreements=[
            Disagreement(j, a[j].repo, a[j], b[j]) for j in shared if a[j].category != b[j].category
        ],
    )
