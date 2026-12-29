"""Context expansion over the synthetic corpus: finds the missing passage, never widens access."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from eka.principals import Directory, load_directory, principals_for
from eka.retrieval.expand import LIMIT, expand_context
from eka.retrieval.keyword import Bm25Retriever
from tests.helpers import Stack

CORPUS = Path(__file__).resolve().parents[2] / "corpus" / "synthetic"
WHO = "Who must approve a purchase of £60,000?"
LEAVE = "How many days of paid annual leave do I get?"


@pytest.fixture(scope="module")
def stack() -> Iterator[Stack]:
    built = Stack(CORPUS, source="synthetic")
    built.run()
    yield built
    built.close()


@pytest.fixture(scope="module")
def directory() -> Directory:
    return load_directory(CORPUS / "principals.json")


def test_a_who_question_gets_the_directory(stack: Stack, directory: Directory) -> None:
    retriever = Bm25Retriever(stack.state)
    who = principals_for(directory.get("bob"))
    first = [
        c for c in retriever.retrieve(WHO, who, 10).chunks if not c.uri.endswith("org-directory.md")
    ]
    passages = expand_context(retriever, WHO, who, first)
    assert len(passages) <= LIMIT
    assert any(c.uri.endswith("org-directory.md") for c in passages)


def test_a_policy_brings_its_other_region(stack: Stack, directory: Directory) -> None:
    retriever = Bm25Retriever(stack.state)
    who = principals_for(directory.get("bob"))
    uk_only = [c for c in retriever.retrieve(LEAVE, who, 30).chunks if "/us/" not in c.uri]
    titles = {c.title for c in expand_context(retriever, LEAVE, who, uk_only)}
    assert "Annual Leave Policy (US)" in titles


def test_nothing_is_added_that_the_caller_may_not_read(stack: Stack, directory: Directory) -> None:
    retriever = Bm25Retriever(stack.state)
    everyone = principals_for(directory.get("bob"))
    first = retriever.retrieve(WHO, everyone, 3).chunks
    nobody = frozenset({"*"})  # public documents only; the corpus has none
    assert expand_context(retriever, WHO, nobody, first) == first
