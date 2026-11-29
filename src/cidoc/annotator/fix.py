"""The fix-commit summary for the --with-fix ablation: changed file names and sizes only.

Fetched from GitHub's compare API (head_sha...fix_sha) and only when --with-fix is
given; the default annotator prompt never sees anything about the fix.
"""

import sqlite3
from typing import Any

from cidoc.agent.context import valid_repo, valid_sha
from cidoc.annotator.prompt import ChangedFile, FixSummary
from cidoc.github_client import GitHubClient


def load_fix_shas(conn: sqlite3.Connection, job_id: int) -> tuple[str | None, str | None]:
    """(head_sha, fix_sha) of a stored failure; (None, None) if it is not in the DB."""
    row = conn.execute(
        "SELECT head_sha, fix_sha FROM failures WHERE job_id = ?", (job_id,)
    ).fetchone()
    return (row[0], row[1]) if row else (None, None)


def _changed_file(f: dict[str, Any]) -> ChangedFile:
    return ChangedFile(
        path=str(f.get("filename", "?")),
        status=str(f.get("status", "?")),
        additions=int(f.get("additions") or 0),
        deletions=int(f.get("deletions") or 0),
    )


def fetch_fix_summary(
    github: GitHubClient, repo: str, head_sha: str | None, fix_sha: str | None
) -> FixSummary | None:
    """What the fix commit changed relative to the failing commit; None if unknown."""
    if not head_sha or not fix_sha:
        return None
    if not valid_repo(repo) or not valid_sha(head_sha) or not valid_sha(fix_sha):
        return None
    if head_sha == fix_sha:
        return FixSummary(same_commit=True)
    data = github.get_json(f"/repos/{repo}/compare/{head_sha}...{fix_sha}")
    files = data.get("files") or [] if isinstance(data, dict) else []
    return FixSummary(
        same_commit=False, files=[_changed_file(f) for f in files if isinstance(f, dict)]
    )
