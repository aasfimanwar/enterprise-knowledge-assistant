"""The audit trail: what it records, and what it can and cannot prove."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from eka.observability.audit import GENESIS, AuditLog, verify


def make(tmp_path: Path, start: datetime | None = None) -> tuple[AuditLog, list[datetime]]:
    clock = [start or datetime(2026, 12, 20, 9, 0, tzinfo=UTC)]
    return AuditLog(tmp_path, clock=lambda: clock[0], fsync=False), clock


def fill(log: AuditLog, n: int = 5) -> None:
    for i in range(n):
        log.write({"event": "query", "request_id": f"r{i}", "outcome": "ok"})


def lines(tmp_path: Path) -> list[str]:
    return [ln for f in sorted(tmp_path.glob("audit-*.jsonl")) for ln in f.read_text().splitlines()]


def test_an_untouched_log_verifies_and_reports_its_head(tmp_path: Path) -> None:
    log, _ = make(tmp_path)
    fill(log)
    result = verify(tmp_path)
    assert result.ok and result.records == 5 and result.files == 1
    assert result.head == log.head != GENESIS
    assert verify(tmp_path, expect_head=log.head).ok


def test_changing_a_record_is_detected_at_the_next_one(tmp_path: Path) -> None:
    log, _ = make(tmp_path)
    fill(log)
    path = next(tmp_path.glob("audit-*.jsonl"))
    rows = path.read_text().splitlines()
    rows[1] = rows[1].replace('"outcome":"ok"', '"outcome":"refused"')
    path.write_text("\n".join(rows) + "\n")
    result = verify(tmp_path)
    assert not result.ok
    assert any(":3:" in p and "chain broken" in p for p in result.problems)


def test_removing_or_reordering_records_is_detected(tmp_path: Path) -> None:
    log, _ = make(tmp_path)
    fill(log, 6)
    path = next(tmp_path.glob("audit-*.jsonl"))
    rows = path.read_text().splitlines()
    path.write_text("\n".join(rows[:2] + rows[3:]) + "\n")  # drop the third
    assert not verify(tmp_path).ok
    path.write_text("\n".join([rows[1], rows[0], *rows[2:]]) + "\n")  # swap the first two
    assert not verify(tmp_path).ok


def test_cutting_records_off_the_end_shows_only_against_a_saved_head(tmp_path: Path) -> None:
    log, _ = make(tmp_path)
    fill(log, 4)
    saved = log.head
    path = next(tmp_path.glob("audit-*.jsonl"))
    rows = path.read_text().splitlines()
    path.write_text("\n".join(rows[:2]) + "\n")
    assert verify(tmp_path).ok  # nothing in the files says three were once there
    assert not verify(tmp_path, expect_head=saved).ok


def test_the_chain_runs_across_days_and_across_restarts(tmp_path: Path) -> None:
    log, clock = make(tmp_path)
    fill(log, 2)
    clock[0] += timedelta(days=1)
    fill(log, 2)
    assert len(list(tmp_path.glob("audit-*.jsonl"))) == 2
    again = AuditLog(tmp_path, clock=lambda: clock[0], fsync=False)
    assert again.head == log.head
    fill(again, 2)
    result = verify(tmp_path)
    assert result.ok and result.records == 6
    assert [json.loads(r)["seq"] for r in lines(tmp_path)] == [1, 2, 3, 4, 5, 6]


def test_a_half_written_last_line_is_reported_and_does_not_stop_logging(tmp_path: Path) -> None:
    log, _ = make(tmp_path)
    fill(log, 2)
    path = next(tmp_path.glob("audit-*.jsonl"))
    path.write_text(path.read_text() + '{"seq":3,"prev"')  # a crash mid-write
    again = AuditLog(tmp_path, fsync=False, clock=lambda: datetime(2026, 12, 20, 9, 5, tzinfo=UTC))
    again.write({"event": "query", "request_id": "after"})
    result = verify(tmp_path)
    assert any("unreadable record" in p for p in result.problems)


def test_removed_older_files_are_a_note_unless_the_start_is_required(tmp_path: Path) -> None:
    log, clock = make(tmp_path)
    fill(log, 2)
    clock[0] += timedelta(days=1)
    fill(log, 2)
    first = sorted(tmp_path.glob("audit-*.jsonl"))[0]
    first.unlink()
    assert verify(tmp_path).ok and verify(tmp_path).notes
    assert not verify(tmp_path, require_genesis=True).ok


def test_healthy_reflects_whether_the_folder_exists(tmp_path: Path) -> None:
    log, _ = make(tmp_path)
    assert log.healthy()
    import shutil

    shutil.rmtree(tmp_path)
    assert not log.healthy()


def test_each_writer_has_its_own_chain_so_two_processes_cannot_corrupt_one(
    tmp_path: Path,
) -> None:
    api = AuditLog(tmp_path, fsync=False, stream="api")
    cli = AuditLog(tmp_path, fsync=False, stream="cli")
    for i in range(3):  # interleaved, as when ingest runs while the service is up
        api.write({"event": "query", "n": i})
        cli.write({"event": "ingest", "n": i})
    result = verify(tmp_path)
    assert result.ok and result.records == 6 and set(result.heads) == {"api", "cli"}
    assert result.heads["api"] == api.head and result.heads["cli"] == cli.head
    assert verify(tmp_path, stream="api", expect_head=api.head).ok
    assert not verify(tmp_path, expect_head=api.head).ok  # ambiguous without a stream


def test_a_stream_name_cannot_smuggle_a_path(tmp_path: Path) -> None:
    import pytest

    with pytest.raises(ValueError):
        AuditLog(tmp_path, stream="../evil")
