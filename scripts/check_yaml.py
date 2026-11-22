"""Parse each YAML file given on the command line; exit 1 if any fails to parse.

Used as a local pre-commit hook instead of the upstream check-yaml hook, whose environment
loads a native extension that Windows Application Control blocked on the dev laptop.
"""

from __future__ import annotations

import sys

import yaml


def main(paths: list[str]) -> int:
    failed = 0
    for path in paths:
        try:
            with open(path, encoding="utf-8") as handle:
                list(yaml.safe_load_all(handle))
        except yaml.YAMLError as exc:
            print(f"{path}: {exc}")
            failed = 1
    return failed


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
