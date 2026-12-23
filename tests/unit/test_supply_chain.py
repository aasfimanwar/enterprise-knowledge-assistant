"""Rules that keep the build's inputs pinned."""

from __future__ import annotations

import re
from pathlib import Path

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
