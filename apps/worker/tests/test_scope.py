import copy

import pytest

from worker.cna.scope import (
    action_key,
    desired_labels,
    merge_scope_body,
    open_pr_issue_numbers,
    package_fingerprint,
    plan_reconciliation,
    rebase_scope_body,
    render_scope_block,
    scope_id_from_body,
    scope_metadata,
)

REVISION = "2026-12-31T18:36:48.117Z"


def package(package_id="RULE-01-TEST", **overrides):
    result = {
        "id": package_id,
        "kind": "rule-implementation",
        "title": f"Title {package_id}",
        "track": "mechanics",
        "status": "ready",
        "priority": "normal",
        "sourceRefs": [{"sourceId": "S1", "pdfPage": 10, "reference": "S1 PDF 10"}],
        "acceptance": ["Implement the sourced case.", "Add tests."],
        "dependsOn": [],
        "legacyIssueNumbers": [],
        "replacesIssueNumbers": [],
        "coveredByIssueNumbers": [],
        "details": {},
    }
    result.update(overrides)
    return result


def baseline(*packages):
    return {
        "schema": "cna-scope-baseline-v1",
        "revision": REVISION,
        "packages": list(packages),
    }


def issue(number=1, body="", **overrides):
    result = {
        "number": number,
        "title": f"Issue {number}",
        "body": body,
        "labels": [],
        "state": "open",
    }
    result.update(overrides)
    return result


def marked_issue(pkg, number=1, **overrides):
    body = merge_scope_body("", pkg, REVISION)
    result = issue(
        number,
        body,
        title=pkg["title"],
        labels=desired_labels(pkg, []),
    )
    result.update(overrides)
    return result


def test_scope_marker_round_trip() -> None:
    body = render_scope_block(package(), REVISION)
    assert scope_id_from_body(body) == "RULE-01-TEST"
    assert scope_metadata(body)["fingerprint"] == package_fingerprint(package())


def test_missing_scope_marker_returns_none() -> None:
    assert scope_id_from_body("ordinary issue") is None


def test_duplicate_scope_markers_are_rejected() -> None:
    body = render_scope_block(package(), REVISION)
    with pytest.raises(ValueError, match="exactly one"):
        scope_id_from_body(body + body)


def test_managed_body_preserves_human_content_on_update() -> None:
    pkg = package()
    original = merge_scope_body("", pkg, REVISION) + "\nHuman notes\n"
    changed = package(title="Changed", acceptance=["New criterion."])
    updated = merge_scope_body(original, changed, "2027-01-01T00:00:00Z")
    assert "Human notes" in updated
    assert "New criterion." in updated
    assert "Implement the sourced case." not in updated


def test_marker_without_managed_block_is_not_overwritten() -> None:
    with pytest.raises(ValueError, match="without a managed"):
        merge_scope_body("<!-- cna-scope-id: RULE-01-TEST -->\nHuman", package(), REVISION)


def test_rebase_uses_current_human_content() -> None:
    pkg = package()
    planned = merge_scope_body("", pkg, REVISION)
    current = merge_scope_body("", pkg, REVISION) + "\nNew human note\n"
    rebased = rebase_scope_body(planned, current)
    assert "New human note" in rebased


def test_plan_creates_ready_issue_with_source_and_acceptance() -> None:
    result = plan_reconciliation(baseline(package()), [], [])
    action = result["actions"][0]
    assert action["kind"] == "create"
    assert "status/ready" in action["labels"]
    assert "S1 PDF 10" in action["body"]
    assert "Implement the sourced case." in action["body"]


def test_second_plan_is_idempotent() -> None:
    pkg = package()
    first = plan_reconciliation(baseline(pkg), [], [])
    created = marked_issue(pkg)
    second = plan_reconciliation(baseline(pkg), [created], [])
    assert first["counts"]["create"] == 1
    assert second["actions"] == []


def test_fingerprint_change_updates_managed_body() -> None:
    pkg = package()
    existing = marked_issue(pkg)
    changed = package(acceptance=["Changed acceptance."])
    result = plan_reconciliation(baseline(changed), [existing], [])
    assert result["counts"]["update"] == 1
    assert "Changed acceptance." in result["actions"][0]["body"]


def test_revision_only_change_is_noop() -> None:
    pkg = package()
    existing = marked_issue(pkg)
    newer = baseline(pkg)
    newer["revision"] = "2027-01-01T00:00:00Z"
    assert plan_reconciliation(newer, [existing], [])["actions"] == []


def test_human_labels_are_preserved() -> None:
    pkg = package()
    existing = marked_issue(pkg, labels=["status/ready", "track/mechanics", "human/keep"])
    changed = package(track="data")
    result = plan_reconciliation(baseline(changed), [existing], [])
    labels = result["actions"][0]["labels"]
    assert "human/keep" in labels
    assert "track/data" in labels
    assert "track/mechanics" not in labels


def test_needs_human_package_is_created_blocked() -> None:
    result = plan_reconciliation(baseline(package(status="needs-human")), [], [])
    labels = result["actions"][0]["labels"]
    assert "needs-human" in labels
    assert "status/blocked" in labels
    assert "status/ready" not in labels


def test_awaiting_source_does_not_create_issue() -> None:
    result = plan_reconciliation(baseline(package(status="awaiting-source")), [], [])
    assert result["actions"] == []


def test_complete_package_without_issue_does_not_create_one() -> None:
    pkg = package(status="complete", completionEvidence={"evidence": "test/example.test.ts"})
    assert plan_reconciliation(baseline(pkg), [], [])["actions"] == []


def test_existing_needs_human_issue_is_protected() -> None:
    pkg = package()
    existing = marked_issue(pkg, labels=["needs-human", "status/blocked"])
    changed = package(acceptance=["Must not be written."])
    result = plan_reconciliation(baseline(changed), [existing], [])
    assert result["actions"] == []
    assert any("protected" in note for note in result["notes"])


def test_in_flight_issue_is_protected() -> None:
    pkg = package()
    existing = marked_issue(pkg, labels=["status/in-flight"])
    changed = package(acceptance=["Must not be written."])
    assert plan_reconciliation(baseline(changed), [existing], [])["actions"] == []


def test_status_review_issue_is_protected() -> None:
    pkg = package()
    existing = marked_issue(pkg, labels=["status/review"])
    changed = package(acceptance=["Must not be written."])
    assert plan_reconciliation(baseline(changed), [existing], [])["actions"] == []


def test_open_refs_pr_protects_issue() -> None:
    pkg = package()
    existing = marked_issue(pkg)
    changed = package(acceptance=["Must not be written."])
    prs = [{"number": 9, "body": f"Refs #{existing['number']}"}]
    result = plan_reconciliation(baseline(changed), [existing], prs)
    assert result["actions"] == []
    assert open_pr_issue_numbers(prs) == {existing["number"]}


def test_duplicate_open_scope_ids_are_not_mutated() -> None:
    pkg = package()
    first = marked_issue(pkg, number=1)
    second = marked_issue(pkg, number=2)
    result = plan_reconciliation(baseline(package(acceptance=["Changed."])), [first, second], [])
    assert result["actions"] == []
    assert any("duplicate open markers" in note for note in result["notes"])


def test_closed_marked_issue_is_not_reopened_or_duplicated() -> None:
    pkg = package()
    closed = marked_issue(pkg, state="closed")
    result = plan_reconciliation(baseline(pkg), [closed], [])
    assert result["actions"] == []
    assert any("not reopened" in note for note in result["notes"])


def test_complete_evidence_closes_marked_issue() -> None:
    pkg = package(status="complete", completionEvidence={"evidence": "test/official.test.ts"})
    existing = marked_issue(package())
    result = plan_reconciliation(baseline(pkg), [existing], [])
    assert result["counts"]["close"] == 1
    assert result["actions"][0]["closeReason"] == "complete"


def test_complete_package_without_evidence_does_not_close() -> None:
    pkg = package(status="complete")
    existing = marked_issue(package())
    result = plan_reconciliation(baseline(pkg), [existing], [])
    assert result["actions"] == []


def test_open_pr_prevents_completion_closure() -> None:
    pkg = package(status="complete", completionEvidence={"evidence": "test/official.test.ts"})
    existing = marked_issue(package())
    result = plan_reconciliation(
        baseline(pkg), [existing], [{"number": 8, "body": "Refs #1"}]
    )
    assert result["actions"] == []


def test_reference_only_closes_marked_issue() -> None:
    pkg = package(status="reference-only")
    existing = marked_issue(package())
    result = plan_reconciliation(baseline(pkg), [existing], [])
    assert result["actions"][0]["closeReason"] == "reference-only"


def test_retirement_without_replacement_proof_does_not_close() -> None:
    pkg = package(
        status="retired",
        retirement={"reason": "Obsolete", "replacedBy": ["RULE-02-NEW"]},
    )
    replacement = package("RULE-02-NEW")
    existing = marked_issue(package())
    result = plan_reconciliation(baseline(pkg, replacement), [existing], [])
    close_actions = [action for action in result["actions"] if action["kind"] == "close"]
    assert close_actions == []


def test_retirement_with_completed_replacement_closes() -> None:
    replacement = package(
        "RULE-02-NEW",
        status="complete",
        completionEvidence={"evidence": "test/replacement.test.ts"},
    )
    pkg = package(
        status="retired",
        retirement={"reason": "Obsolete", "replacedBy": [replacement["id"]]},
    )
    existing = marked_issue(package())
    result = plan_reconciliation(baseline(pkg, replacement), [existing], [])
    assert any(action.get("closeReason") == "retired" for action in result["actions"])


def test_ready_decomposition_does_not_close_replaced_umbrella() -> None:
    pkg = package(kind="rule-decomposition", replacesIssueNumbers=[50])
    umbrella = issue(50, title="Broad umbrella")
    result = plan_reconciliation(baseline(pkg), [umbrella], [])
    assert [action["kind"] for action in result["actions"]] == ["create"]
    assert any("replacement proof incomplete" in note for note in result["notes"])


def test_completed_decomposition_can_close_replaced_umbrella() -> None:
    pkg = package(
        kind="rule-decomposition",
        status="complete",
        completionEvidence={"evidence": "docs/scope-baseline.json detailed packages"},
        replacesIssueNumbers=[50],
    )
    umbrella = issue(50, title="Broad umbrella")
    result = plan_reconciliation(baseline(pkg), [umbrella], [])
    assert any(
        action["kind"] == "close" and action["number"] == 50
        for action in result["actions"]
    )


def test_protected_umbrella_is_not_closed_by_replacement() -> None:
    pkg = package(
        kind="rule-decomposition",
        status="complete",
        completionEvidence={"evidence": "docs/scope-baseline.json"},
        replacesIssueNumbers=[50],
    )
    umbrella = issue(50, labels=["needs-human"])
    result = plan_reconciliation(baseline(pkg), [umbrella], [])
    assert not any(action["kind"] == "close" for action in result["actions"])


def test_legacy_issue_is_adopted_without_losing_body() -> None:
    pkg = package("LEGACY-7", legacyIssueNumbers=[7])
    legacy = issue(7, "Original human scope", title="Original title")
    result = plan_reconciliation(baseline(pkg), [legacy], [])
    action = result["actions"][0]
    assert action["kind"] == "update"
    assert action["reason"] == "adopt legacy mapping"
    assert "Original human scope" in action["body"]
    assert action["title"] == "Original title"


def test_legacy_issue_with_conflicting_marker_is_not_adopted() -> None:
    pkg = package("LEGACY-7", legacyIssueNumbers=[7])
    other = marked_issue(package("RULE-OTHER"), number=7)
    result = plan_reconciliation(baseline(pkg), [other], [])
    assert result["actions"] == []
    assert any("but marked" in note for note in result["notes"])


def test_open_covering_legacy_issue_suppresses_duplicate() -> None:
    pkg = package(coveredByIssueNumbers=[7])
    covering = issue(7)
    result = plan_reconciliation(baseline(pkg), [covering], [])
    assert result["actions"] == []
    assert any("no duplicate created" in note for note in result["notes"])


def test_closed_covering_issue_does_not_suppress_package() -> None:
    pkg = package(coveredByIssueNumbers=[7])
    covering = issue(7, state="closed")
    result = plan_reconciliation(baseline(pkg), [covering], [])
    assert result["counts"]["create"] == 1


def test_unmarked_same_title_is_treated_as_uncertain() -> None:
    pkg = package()
    existing = issue(4, title=pkg["title"])
    result = plan_reconciliation(baseline(pkg), [existing], [])
    assert result["actions"] == []
    assert any("adoption skipped" in note for note in result["notes"])


def test_open_dependency_becomes_github_dependency() -> None:
    dependency = package("RULE-DEP")
    dependent = package("RULE-DEPENDENT", dependsOn=[dependency["id"]])
    dependency_issue = marked_issue(dependency, number=10)
    result = plan_reconciliation(baseline(dependency, dependent), [dependency_issue], [])
    action = next(action for action in result["actions"] if action["packageId"] == dependent["id"])
    assert "depends/10" in action["labels"]
    assert "depends-on: #10" in action["body"]
    assert "status/ready" in action["labels"]


def test_unfiled_dependency_blocks_dependent_creation() -> None:
    dependency = package("RULE-DEP")
    dependent = package("RULE-DEPENDENT", dependsOn=[dependency["id"]])
    result = plan_reconciliation(baseline(dependency, dependent), [], [])
    action = next(action for action in result["actions"] if action["packageId"] == dependent["id"])
    assert "status/blocked" in action["labels"]
    assert "status/ready" not in action["labels"]
    assert action["unresolvedDependencies"] == [dependency["id"]]


def test_completed_dependency_does_not_block() -> None:
    dependency = package(
        "RULE-DEP", status="complete", completionEvidence={"evidence": "test/dep.test.ts"}
    )
    dependent = package("RULE-DEPENDENT", dependsOn=[dependency["id"]])
    result = plan_reconciliation(baseline(dependency, dependent), [], [])
    action = next(action for action in result["actions"] if action["packageId"] == dependent["id"])
    assert "status/ready" in action["labels"]


def test_orphan_scope_marker_is_not_closed() -> None:
    orphan = marked_issue(package("RULE-ORPHAN"))
    result = plan_reconciliation(baseline(package()), [orphan], [])
    assert not any(action["kind"] == "close" and action.get("number") == 1 for action in result["actions"])
    assert any("absent from the baseline" in note for note in result["notes"])


def test_retirement_replacement_cycle_is_not_proof() -> None:
    first = package(
        "RULE-A",
        status="retired",
        retirement={"reason": "cycle", "replacedBy": ["RULE-B"]},
    )
    second = package(
        "RULE-B",
        status="retired",
        retirement={"reason": "cycle", "replacedBy": ["RULE-A"]},
    )
    existing = marked_issue(package("RULE-A"), number=1)
    result = plan_reconciliation(baseline(first, second), [existing], [])
    assert not any(action["kind"] == "close" for action in result["actions"])


def test_duplicate_baseline_ids_are_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate baseline package"):
        plan_reconciliation(baseline(package(), package()), [], [])


def test_action_keys_distinguish_closure_reasons() -> None:
    first = {"kind": "close", "packageId": "A", "number": 1, "closeReason": "complete"}
    second = {"kind": "close", "packageId": "A", "number": 1, "closeReason": "retired"}
    assert action_key(first) != action_key(second)


def test_planner_does_not_mutate_inputs() -> None:
    pkg = package()
    base = baseline(pkg)
    issues = [issue(3)]
    snapshot = copy.deepcopy((base, issues))
    plan_reconciliation(base, issues, [])
    assert (base, issues) == snapshot
