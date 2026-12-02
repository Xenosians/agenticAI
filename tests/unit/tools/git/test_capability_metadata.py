from subagents.core.tooling.capabilities import (
    build_capability_spec,
)
from config import Settings
from services import git_repositories
import pytest


@pytest.mark.parametrize("aliases", [("ai", "backend", "frontend"), ("code", "service")])
def test_git_repository_capability_exposes_configured_aliases(monkeypatch, tmp_path, aliases):
    configured = {name: tmp_path / name for name in aliases}
    settings = Settings(_env_file=None, git_repositories=configured, git_default_repository=aliases[0])
    monkeypatch.setattr(git_repositories, "get_settings", lambda: settings)
    monkeypatch.setattr(git_repositories, "workspace_root", lambda: tmp_path)

    spec = (
        build_capability_spec(
            "workspace_git_log"
        )
    )

    repository_schema = (
        spec[
            "argument_schema"
        ][
            "repository"
        ]
    )

    assert (
        "enum"
        in repository_schema
    )

    values = (
        repository_schema[
            "enum"
        ]
    )

    assert set(values) == set(aliases)

    # Physical workspace paths must never become model-facing
    # repository values.
    for value in values:

        assert (
            "/"
            not in value
        )

        assert (
            "\\"
            not in value
        )


def test_explicit_repositories_replace_the_environments_list_instead_of_merging_with_it(monkeypatch, tmp_path):
    """pydantic-settings deep-merges dict fields across sources: GIT_REPOSITORIES in the environment used to add
    its repositories to an explicitly configured set (found by the clean CI run, 2 Dec 2026). A repository
    allow-list is replaced, never merged: only the explicit repositories may be named."""
    import json

    monkeypatch.setenv("GIT_REPOSITORIES", json.dumps({"ai": str(tmp_path / "ai"), "backend": str(tmp_path / "b")}))
    explicit = Settings(_env_file=None, git_repositories={"code": tmp_path / "code"}, git_default_repository="code")
    assert set(explicit.git_repositories) == {"code"}
    from_environment = Settings(_env_file=None)
    assert set(from_environment.git_repositories) == {"ai", "backend"}
