import gzip
import json
import sqlite3
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from cidoc.cli import app
from cidoc.db import DB_FILENAME, connect
from cidoc.miner.discover import RepoInfo, save_repo
from cidoc.miner.reredact import find_reredact_targets, line_count, reredact_logs
from cidoc.miner.runs import FailedJob, insert_failure, log_relpath
from cidoc.redact import REDACTOR_VERSION

# Fake values for tests only, built at runtime; never put real credentials here.
FAKE_KEY = "Xq7" + "Lm2Rp9Tv4Wz8Kd3Hn6Bc1Gs5Jf0Ya"
FAKE_SB = "sb" + "_publishable_" + "Ab1Cd2Ef3Gh4Ij5Kl6Mn7Op8Qr9St0Uv"
NOW = datetime(2026, 10, 31, tzinfo=UTC)
REPO = "o/app"
TS = "2026-10-01T12:00:00.1234567Z "
# Stored under redactor v3: the new rules catch two values, one old mask stays as is.
OLD_LOG = (
    f"{TS}##[group]Run flutter build apk\n"
    f"{TS}  POCKETBASE_ENCRYPTION_KEY: {FAKE_KEY}\n"
    f"{TS}  SUPABASE_PUBLISHABLE_KEY: {FAKE_SB}\r\n"
    f"{TS}  token: [REDACTED:github_token]\n"
    f"{TS}  key: Linux-pub-8f14e45fceea167a5a36dedd4bea2543\n"
    f"{TS}BUILD FAILED in 2m 13s\n"
)
CLEAN_LOG = f"{TS}plain log\n{TS}BUILD FAILED\n"
# An unmasked private-key block: masking it would merge lines.
KEY_BLOCK_LOG = (
    "-----BEGIN RSA PRIVATE KEY-----\n"
    + ("QmFzZTY0U2VjcmV0VmFsdWU" * 3)[:56]
    + "\n-----END RSA PRIVATE KEY-----\nafter\n"
)


def stored_failure(
    conn: sqlite3.Connection, data_dir: Path, job_id: int, text: str, version: int = 3
) -> None:
    relpath = log_relpath(REPO, job_id)
    dest = data_dir / relpath
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(gzip.compress(text.encode()))
    insert_failure(
        conn,
        FailedJob(
            job_id=job_id,
            repo=REPO,
            run_id=job_id,
            workflow_name="CI",
            workflow_path=".github/workflows/ci.yml",
            event="push",
            head_branch="main",
            head_sha="abc",
            fix_sha=None,
            failed_steps=["Build"],
            runner_os="Linux",
            created_at="2026-10-20T00:00:00Z",
            log_path=relpath.as_posix(),
            log_bytes=len(text),
            redactions=text.count("[REDACTED:"),
            redaction_counts={"github_token": text.count("[REDACTED:github_token]")},
        ),
    )
    conn.execute("UPDATE failures SET redactor_version = ? WHERE job_id = ?", (version, job_id))
    conn.commit()


def populate(conn: sqlite3.Connection, data_dir: Path) -> None:
    save_repo(conn, RepoInfo(REPO, 300, "main"), NOW)
    stored_failure(conn, data_dir, 1, OLD_LOG)  # new masks
    stored_failure(conn, data_dir, 2, CLEAN_LOG)  # old version, nothing new
    stored_failure(conn, data_dir, 3, OLD_LOG, version=REDACTOR_VERSION)  # already current


def stored_text(data_dir: Path, job_id: int) -> str:
    with gzip.open(data_dir / log_relpath(REPO, job_id), "rt", newline="") as fh:
        text: str = fh.read()
    return text


def row(conn: sqlite3.Connection, job_id: int) -> sqlite3.Row:
    result: sqlite3.Row = conn.execute(
        "SELECT * FROM failures WHERE job_id = ?", (job_id,)
    ).fetchone()
    return result


@pytest.fixture
def conn(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    db = connect(tmp_path / DB_FILENAME)
    populate(db, tmp_path)
    yield db
    db.close()


def test_targets_are_logs_below_current_version(conn: sqlite3.Connection) -> None:
    assert [t.job_id for t in find_reredact_targets(conn)] == [1, 2]


def test_dry_run_reports_and_writes_nothing(conn: sqlite3.Connection, tmp_path: Path) -> None:
    before = [tuple(row(conn, i)) for i in (1, 2)]

    result = reredact_logs(conn, tmp_path, find_reredact_targets(conn))

    assert result.counts == {"env_key_assignment": 1, "supabase_key": 1}
    assert (result.targets, result.changed, result.written, result.errors) == (2, 1, 0, [])
    assert stored_text(tmp_path, 1) == OLD_LOG
    assert [tuple(row(conn, i)) for i in (1, 2)] == before
    # Examples point at the right lines and never show the value.
    assert [ex.line_no for ex in result.examples] == [2, 3]
    for ex in result.examples:
        assert FAKE_KEY not in ex.snippet and FAKE_SB not in ex.snippet
    assert "[REDACTED:env_key_assignment]" in result.examples[0].snippet


def test_examples_are_capped(conn: sqlite3.Connection, tmp_path: Path) -> None:
    result = reredact_logs(conn, tmp_path, find_reredact_targets(conn), max_examples=1)

    assert len(result.examples) == 1


def test_apply_rewrites_log_keeping_line_numbers(conn: sqlite3.Connection, tmp_path: Path) -> None:
    result = reredact_logs(conn, tmp_path, find_reredact_targets(conn), apply=True)

    text = stored_text(tmp_path, 1)
    assert (result.written, result.errors) == (1, [])
    assert FAKE_KEY not in text and FAKE_SB not in text
    assert line_count(text) == line_count(OLD_LOG)
    old_lines, new_lines = OLD_LOG.split("\n"), text.split("\n")
    assert [i for i, (a, b) in enumerate(zip(old_lines, new_lines, strict=True)) if a != b] == [
        1,
        2,
    ]
    assert new_lines[1] == f"{TS}  POCKETBASE_ENCRYPTION_KEY: [REDACTED:env_key_assignment]"
    assert new_lines[2].endswith("[REDACTED:supabase_key]\r")  # CR kept

    r = row(conn, 1)
    assert r["redactor_version"] == REDACTOR_VERSION
    assert json.loads(r["redaction_counts"]) == {
        "env_key_assignment": 1,
        "github_token": 1,
        "supabase_key": 1,
    }
    assert r["redactions"] == 3
    assert r["log_bytes"] == len(text.encode())


def test_apply_stamps_unchanged_log_without_rewriting(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    path = tmp_path / log_relpath(REPO, 2)
    mtime = path.stat().st_mtime_ns

    reredact_logs(conn, tmp_path, find_reredact_targets(conn), apply=True)

    assert path.stat().st_mtime_ns == mtime
    assert row(conn, 2)["redactor_version"] == REDACTOR_VERSION
    assert find_reredact_targets(conn) == []


def test_apply_is_idempotent(conn: sqlite3.Connection, tmp_path: Path) -> None:
    targets = find_reredact_targets(conn)
    reredact_logs(conn, tmp_path, targets, apply=True)
    first = stored_text(tmp_path, 1)

    again = reredact_logs(conn, tmp_path, targets, apply=True)

    assert stored_text(tmp_path, 1) == first
    assert again.counts == {}


def test_line_count_change_aborts_that_log_only(conn: sqlite3.Connection, tmp_path: Path) -> None:
    stored_failure(conn, tmp_path, 4, KEY_BLOCK_LOG)

    result = reredact_logs(conn, tmp_path, find_reredact_targets(conn), apply=True)

    assert [job_id for job_id, _ in result.errors] == [4]
    assert "line count would change (5 -> 3)" in result.errors[0][1]
    assert stored_text(tmp_path, 4) == KEY_BLOCK_LOG
    assert row(conn, 4)["redactor_version"] == 3
    assert row(conn, 1)["redactor_version"] == REDACTOR_VERSION  # others still done


def test_missing_log_is_an_error(conn: sqlite3.Connection, tmp_path: Path) -> None:
    (tmp_path / log_relpath(REPO, 2)).unlink()

    result = reredact_logs(conn, tmp_path, find_reredact_targets(conn), apply=True)

    assert result.errors == [(2, "log file missing")]
    assert row(conn, 2)["redactor_version"] == 3


@pytest.fixture
def cli_env(data_dir: Path) -> Iterator[Path]:
    db = connect(data_dir / DB_FILENAME)
    populate(db, data_dir)
    db.close()
    yield data_dir


def test_cli_dry_run_is_default(cli_env: Path) -> None:
    result = CliRunner().invoke(app, ["mine", "reredact"], terminal_width=200)

    assert result.exit_code == 0, result.output
    assert "env_key_assignment" in result.output and "supabase_key" in result.output
    assert "[REDACTED:env_key_assignment]" in result.output
    assert FAKE_KEY not in result.output and FAKE_SB not in result.output
    assert "Dry run: nothing written" in result.output
    assert stored_text(cli_env, 1) == OLD_LOG


def test_cli_apply_writes_and_reports(cli_env: Path) -> None:
    result = CliRunner().invoke(app, ["mine", "reredact", "--apply"], terminal_width=200)

    assert result.exit_code == 0, result.output
    assert "Rewrote 1 logs; 2 rows now at version" in result.output
    assert FAKE_KEY not in stored_text(cli_env, 1)

    again = CliRunner().invoke(app, ["mine", "reredact"], terminal_width=200)
    assert "All stored logs are at redactor version" in again.output


def test_cli_exits_nonzero_on_errors(cli_env: Path) -> None:
    db = connect(cli_env / DB_FILENAME)
    stored_failure(db, cli_env, 4, KEY_BLOCK_LOG)
    db.close()

    result = CliRunner().invoke(app, ["mine", "reredact", "--apply"], terminal_width=200)

    assert result.exit_code == 1
    assert "job 4: line count would change" in result.output
