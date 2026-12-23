"""Documents that list things must not fall behind the things they list."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_the_decision_index_lists_every_decision_record() -> None:
    records = set(re.findall(r"(?m)^## (ADR-\d{3}):", (ROOT / "DECISIONS.md").read_text()))
    index = (ROOT / "docs" / "decisions.md").read_text()
    missing = {r for r in records if f"| {r} |" not in index}
    assert records and not missing, f"add to docs/decisions.md: {sorted(missing)}"


def test_the_readme_links_only_to_files_that_exist() -> None:
    text = (ROOT / "README.md").read_text()
    for target in re.findall(r"\]\(((?!https?:|#)[^)\s]+)\)", text):
        assert (ROOT / target.split("#")[0]).exists(), f"README links to missing {target}"


def test_every_command_the_readme_runs_is_a_real_subcommand() -> None:
    from eka.cli import build_parser

    text = (ROOT / "README.md").read_text()
    parser = build_parser()
    commands = re.findall(
        r"(?m)^(?:uv run |docker compose [^\n]*?cli )?(eka [a-z-]+(?: [a-z-]+)?)", text
    )
    assert len(commands) >= 8
    for line in commands:
        argv = line.split()[1:]
        action = next(a for a in parser._actions if getattr(a, "choices", None))
        assert argv[0] in (action.choices or {}), f"README uses an unknown command: {line}"
