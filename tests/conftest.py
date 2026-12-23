"""Shared test setup."""

from __future__ import annotations

from collections.abc import Iterator

import pytest


@pytest.fixture(scope="session", autouse=True)
def _audit_goes_to_a_temporary_folder(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Tests that build the service or run an ingest would otherwise append to ``data/audit`` in
    the working directory. In the verify container that is the real data folder, mounted from the
    host and written as root, so the records would be fake and the files unwritable by the real
    commands afterwards."""
    patch = pytest.MonkeyPatch()
    patch.setenv("EKA_AUDIT_DIR", str(tmp_path_factory.mktemp("audit")))
    yield
    patch.undo()
