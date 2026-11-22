import pytest
from pydantic import ValidationError

from eka.config import Settings, load_profile


def test_default_profile_is_lite(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EKA_PROFILE", raising=False)
    settings = Settings(_env_file=None)
    profile = load_profile(settings)
    assert profile.name == "lite"
    assert profile.embedding_dim == 384


def test_full_profile_uses_larger_embedder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EKA_PROFILE", "full")
    profile = load_profile(Settings(_env_file=None))
    assert profile.name == "full"
    assert profile.embedding_dim == 768


def test_profiles_never_share_an_embedding_dimension() -> None:
    lite = load_profile(Settings(profile="lite"))
    full = load_profile(Settings(profile="full"))
    # A vector index has one fixed dimension, so profiles need separate indexes.
    assert lite.embedding_dim != full.embedding_dim


def test_unknown_profile_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(profile="huge")
