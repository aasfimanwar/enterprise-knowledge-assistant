"""Rules that keep the build's inputs pinned."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_every_github_action_is_pinned_to_a_full_commit() -> None:
    """A tag can be moved to different code after you reviewed it; a commit hash cannot."""
    uses = []
    for workflow in (ROOT / ".github" / "workflows").glob("*.yml"):
        for line in workflow.read_text(encoding="utf-8").splitlines():
            if m := re.search(r"uses:\s*(\S+)", line):
                uses.append((workflow.name, m.group(1)))
    assert uses
    for name, ref in uses:
        if ref.startswith("./"):
            continue
        assert re.fullmatch(r"[\w.\-]+/[\w.\-/]+@[0-9a-f]{40}", ref), f"{name}: {ref} is not pinned"


def test_dependabot_keeps_the_pins_and_the_lockfile_current() -> None:
    text = (ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8")
    assert "github-actions" in text and "uv" in text


def test_the_suite_never_writes_to_the_real_audit_folder() -> None:
    """The default is data/audit beside the working directory; the suite must have moved it."""
    from eka.config import Settings

    audit_dir = Settings(_env_file=None).audit_dir
    assert audit_dir.is_absolute() and audit_dir != ROOT / "data" / "audit"


def _ignored_advisories() -> list[str]:
    text = (ROOT / ".github" / "workflows" / "audit.yml").read_text(encoding="utf-8")
    return re.findall(r"--ignore-vuln\s+(\S+)", text)


def test_every_ignored_advisory_is_written_down_with_a_reason() -> None:
    security = (ROOT / "docs" / "security.md").read_text(encoding="utf-8")
    ignored = _ignored_advisories()
    assert ignored, "the accepted-risk list is empty; remove this test and the table"
    for advisory in ignored:
        assert advisory in security, f"{advisory} is ignored in audit.yml but not in security.md"


def test_an_accepted_risk_is_reviewed_by_its_date() -> None:
    security = (ROOT / "docs" / "security.md").read_text(encoding="utf-8")
    dates = re.findall(r"Review by: (\d{4}-\d{2}-\d{2})", security)
    assert dates
    for due in dates:
        assert date.today() <= date.fromisoformat(due), (
            f"an accepted dependency risk was due for review on {due}: check whether a fix "
            "exists, then update the date or remove the ignore"
        )


def test_our_code_does_not_use_the_package_whose_advisory_is_accepted() -> None:
    """The reason for accepting the Pillow advisory is that nothing here uses Pillow."""
    for path in (ROOT / "src").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"(?m)^\s*(?:from|import)\s+PIL\b", text), path
        assert "ImageMath" not in text, path


def test_upgrading_a_parser_library_changes_every_documents_fingerprint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A new pypdf can extract different text from the same file, so the index must be rebuilt."""
    import importlib.metadata as md
    from datetime import UTC, datetime

    from eka.documents import SourceItem
    from eka.ingestion import pipeline
    from eka.ingestion.chunking import ChunkConfig

    item = SourceItem(
        source="s",
        uri="a.txt",
        title="t",
        doc_type="txt",
        last_modified=datetime(2025, 1, 1, tzinfo=UTC),
        acl=("*",),
        department="hr",
        sensitivity="internal",
    )
    before = pipeline._meta_hash(item, ChunkConfig(), "model")
    real = md.version
    monkeypatch.setattr(md, "version", lambda n: "99.0" if n == "pypdf" else real(n))
    assert pipeline._meta_hash(item, ChunkConfig(), "model") != before
    assert "pypdf==99.0" in pipeline.parser_fingerprint()
