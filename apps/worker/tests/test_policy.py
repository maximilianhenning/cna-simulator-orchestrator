import pytest

from worker.cna.models import PrView
from worker.cna.policy import check_file_safety, evaluate_merge

OWNERSHIP = {"data": ["docs/", "src/scenario/charts.ts"]}


def make_pr(**overrides) -> PrView:
    params = {
        "number": 10,
        "state": "open",
        "merged": False,
        "head_sha": "abc123",
        "checks_passing": True,
        "checks_pending": False,
        "labels": [],
        "files": ["docs/AUTOMATION.md"],
    }
    params.update(overrides)
    return PrView(**params)


def test_green_pr_in_scope_is_approved() -> None:
    decision = evaluate_merge(make_pr(), "data", OWNERSHIP)
    assert decision.approved


def test_pending_checks_hold_merge() -> None:
    decision = evaluate_merge(make_pr(checks_passing=False, checks_pending=True), "data", OWNERSHIP)
    assert not decision.approved
    assert decision.reason == "checks pending"


def test_failing_checks_hold_merge() -> None:
    decision = evaluate_merge(make_pr(checks_passing=False), "data", OWNERSHIP)
    assert not decision.approved
    assert "failing" in decision.reason


def test_needs_human_label_holds_merge() -> None:
    decision = evaluate_merge(make_pr(labels=["needs-human"]), "data", OWNERSHIP)
    assert not decision.approved
    assert decision.reason == "human review required"


def test_files_outside_track_ownership_hold_merge() -> None:
    decision = evaluate_merge(make_pr(files=["src/engine/engine.ts"]), "data", OWNERSHIP)
    assert not decision.approved
    assert "outside track ownership" in decision.reason


def test_exact_file_ownership_matches() -> None:
    decision = evaluate_merge(make_pr(files=["src/scenario/charts.ts"]), "data", OWNERSHIP)
    assert decision.approved


def test_unknown_track_holds_merge() -> None:
    decision = evaluate_merge(make_pr(), "map", OWNERSHIP)
    assert not decision.approved


def test_shared_files_are_owned_by_every_track() -> None:
    ownership = {**OWNERSHIP, "shared": ["docs/rules-coverage.md"]}
    decision = evaluate_merge(make_pr(files=["docs/rules-coverage.md"]), "data", ownership)
    assert decision.approved


def test_already_merged_is_idempotent() -> None:
    decision = evaluate_merge(make_pr(merged=True, state="closed"), "data", OWNERSHIP)
    assert not decision.approved
    assert decision.reason == "already merged"


def _files(*paths: str) -> list[dict]:
    return [{"filename": p} for p in paths]


def test_file_safety_accepts_normal_source_files() -> None:
    assert check_file_safety(_files("src/engine/engine.ts", "test/engine.test.ts", "docs/AUTOMATION.md")) == []


def test_file_safety_blocks_binary_image_extensions() -> None:
    issues = check_file_safety(_files("docs/sources/pages/page-188.jpg"))
    assert any("binary/artifact" in i for i in issues)


def test_file_safety_blocks_pdf() -> None:
    issues = check_file_safety(_files("docs/rulebook.pdf"))
    assert any("binary/artifact" in i for i in issues)


def test_file_safety_blocks_png() -> None:
    issues = check_file_safety(_files("assets/chart.png"))
    assert any("binary/artifact" in i for i in issues)


def test_file_safety_blocks_source_pages_directory() -> None:
    issues = check_file_safety(_files("docs/sources/pages/page-96.png"))
    assert any("provenance" in i for i in issues)


def test_file_safety_blocks_forbidden_directories() -> None:
    for path in ("node_modules/foo/index.js", ".cache/sources/page.png", "dist/bundle.js", "coverage/lcov.info"):
        issues = check_file_safety(_files(path))
        assert any("forbidden directory" in i for i in issues), path


def test_file_safety_blocks_pyc_and_archives() -> None:
    for path in ("src/foo.pyc", "backup.tar.gz", "vendor/lib.zip"):
        issues = check_file_safety(_files(path))
        assert any("binary/artifact" in i for i in issues), path


def test_file_safety_handles_empty_filename() -> None:
    assert check_file_safety([{"filename": ""}]) == []


def test_file_safety_catches_multiple_issues_in_one_pr() -> None:
    issues = check_file_safety(_files(
        "src/engine/engine.ts",
        "docs/sources/pages/page-188.jpg",
        "node_modules/left-pad/index.js",
    ))
    assert len(issues) >= 2
