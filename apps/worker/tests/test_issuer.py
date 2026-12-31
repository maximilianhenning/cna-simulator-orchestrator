import asyncio
import copy
import json
from datetime import timedelta

import pytest
from mistralai.workflows.testing import create_test_worker

from worker.cna.github import GitHubClient
from worker.cna.scope import plan_reconciliation
from worker.workflows.issuer import (
    CnaIssuerWorkflow,
    apply_scope_plan,
    fetch_scope_state,
    plan_scope_reconciliation,
)
from test_scope import baseline, marked_issue, package, issue


class FakeGitHubClient:
    def __init__(self, baseline_data, issues=None, open_prs=None):
        self.baseline = copy.deepcopy(baseline_data)
        self.issues = copy.deepcopy(issues or [])
        self.open_prs = copy.deepcopy(open_prs or [])
        self.created = []
        self.updated = []
        self.closed = []
        self.labels = set()
        self.open_pr_override = None

    async def get_file_content(self, path, ref="main"):
        assert path == "docs/scope-baseline.json"
        return json.dumps(self.baseline)

    async def list_all_open_issues(self):
        return copy.deepcopy([row for row in self.issues if row["state"] == "open"])

    async def list_all_closed_issues(self):
        return copy.deepcopy([row for row in self.issues if row["state"] == "closed"])

    async def list_open_prs(self):
        return copy.deepcopy(self.open_prs)

    async def get_issue(self, number):
        return copy.deepcopy(next(row for row in self.issues if row["number"] == number))

    async def find_open_pr_for_issue(self, number):
        if self.open_pr_override is not None:
            return self.open_pr_override
        for pr in self.open_prs:
            if f"#{number}" in pr.get("body", ""):
                return pr
        return None

    async def ensure_label(self, label):
        self.labels.add(label)

    async def create_issue(self, title, body, labels):
        number = max([row["number"] for row in self.issues] or [0]) + 1
        row = {
            "number": number,
            "title": title,
            "body": body,
            "labels": list(labels),
            "state": "open",
        }
        self.issues.append(row)
        self.created.append(row)
        return number

    async def update_issue(self, number, *, title=None, body=None, labels=None, state=None):
        row = next(row for row in self.issues if row["number"] == number)
        if title is not None:
            row["title"] = title
        if body is not None:
            row["body"] = body
        if labels is not None:
            row["labels"] = list(labels)
        if state is not None:
            row["state"] = state
        self.updated.append((number, title, body, labels, state))

    async def close_issue(self, number, reason):
        row = next(row for row in self.issues if row["number"] == number)
        row["state"] = "closed"
        self.closed.append((number, reason))


def install_client(monkeypatch, client):
    monkeypatch.setattr(GitHubClient, "from_env", classmethod(lambda cls: client))


@pytest.mark.asyncio
async def test_dry_run_applies_zero_mutations_without_a_client(monkeypatch) -> None:
    plan = plan_reconciliation(baseline(package()), [], [])
    monkeypatch.setattr(
        GitHubClient,
        "from_env",
        classmethod(lambda cls: (_ for _ in ()).throw(AssertionError("client used"))),
    )
    result = await apply_scope_plan(plan, True, 20)
    assert result["mutations"] == []
    assert result["deferred"] == []


@pytest.mark.asyncio
async def test_apply_enforces_mutation_bound(monkeypatch) -> None:
    data = baseline(package("RULE-A"), package("RULE-B"))
    plan = plan_reconciliation(data, [], [])
    client = FakeGitHubClient(data)
    install_client(monkeypatch, client)
    result = await apply_scope_plan(plan, False, 1)
    assert len(result["mutations"]) == 1
    assert len(client.created) == 1
    assert len(result["deferred"]) == 1


@pytest.mark.asyncio
async def test_zero_mutation_bound_defers_every_action(monkeypatch) -> None:
    data = baseline(package())
    plan = plan_reconciliation(data, [], [])
    client = FakeGitHubClient(data)
    install_client(monkeypatch, client)
    result = await apply_scope_plan(plan, False, 0)
    assert result["mutations"] == []
    assert len(result["deferred"]) == 1
    assert client.created == []


@pytest.mark.asyncio
async def test_stale_create_is_not_applied(monkeypatch) -> None:
    pkg = package()
    plan = plan_reconciliation(baseline(pkg), [], [])
    client = FakeGitHubClient(baseline(pkg), [marked_issue(pkg)])
    install_client(monkeypatch, client)
    result = await apply_scope_plan(plan, False, 20)
    assert result["mutations"] == []
    assert client.created == []
    assert any("stale" in note for note in result["notes"])


@pytest.mark.asyncio
async def test_update_rebase_preserves_concurrent_human_note(monkeypatch) -> None:
    original = package()
    existing = marked_issue(original)
    plan = plan_reconciliation(
        baseline(package(acceptance=["Replacement criterion."])), [existing], []
    )
    current = copy.deepcopy(existing)
    current["body"] += "\nConcurrent human note\n"
    current["labels"].append("human/new")
    client = FakeGitHubClient(
        baseline(package(acceptance=["Replacement criterion."])), [current]
    )
    install_client(monkeypatch, client)
    result = await apply_scope_plan(plan, False, 20)
    assert len(result["mutations"]) == 1
    updated_body = client.issues[0]["body"]
    assert "Concurrent human note" in updated_body
    assert "Replacement criterion." in updated_body
    assert "human/new" in client.issues[0]["labels"]


@pytest.mark.asyncio
async def test_close_rechecks_open_pr_before_mutating(monkeypatch) -> None:
    complete = package(
        status="complete", completionEvidence={"evidence": "test/official.test.ts"}
    )
    existing = marked_issue(package())
    data = baseline(complete)
    plan = plan_reconciliation(data, [existing], [])
    client = FakeGitHubClient(data, [existing])
    client.open_pr_override = {"number": 99, "body": "Refs #1"}
    install_client(monkeypatch, client)
    result = await apply_scope_plan(plan, False, 20)
    assert result["mutations"] == []
    assert client.closed == []
    assert client.issues[0]["state"] == "open"


@pytest.mark.asyncio
async def test_proof_backed_close_allowed_from_status_review(monkeypatch) -> None:
    complete = package(
        status="complete", completionEvidence={"evidence": "test/official.test.ts"}
    )
    existing = marked_issue(package(), labels=["status/review"])
    data = baseline(complete)
    plan = plan_reconciliation(data, [existing], [])
    client = FakeGitHubClient(data, [existing])
    install_client(monkeypatch, client)
    result = await apply_scope_plan(plan, False, 20)
    assert result["mutations"][0]["kind"] == "close"
    assert client.issues[0]["state"] == "closed"


@pytest.mark.asyncio
async def test_replacement_close_supports_an_unmarked_legacy_issue(monkeypatch) -> None:
    replacement = package(
        kind="rule-decomposition",
        status="complete",
        completionEvidence={"evidence": "docs/scope-baseline.json"},
        replacesIssueNumbers=[50],
    )
    umbrella = issue(50, title="Broad umbrella")
    data = baseline(replacement)
    plan = plan_reconciliation(data, [umbrella], [])
    client = FakeGitHubClient(data, [umbrella])
    install_client(monkeypatch, client)
    result = await apply_scope_plan(plan, False, 20)
    assert any(mutation["kind"] == "close" for mutation in result["mutations"])
    assert client.issues[0]["state"] == "closed"


@pytest.mark.asyncio
async def test_apply_adopts_unmarked_legacy_issue(monkeypatch) -> None:
    pkg = package("LEGACY-7", legacyIssueNumbers=[7])
    legacy = issue(7, "Original human scope", title="Original title")
    data = baseline(pkg)
    plan = plan_reconciliation(data, [legacy], [])
    client = FakeGitHubClient(data, [legacy])
    install_client(monkeypatch, client)
    result = await apply_scope_plan(plan, False, 20)
    assert result["mutations"] == [
        {"kind": "update", "packageId": "LEGACY-7", "number": 7}
    ]
    assert "cna-scope-id: LEGACY-7" in client.issues[0]["body"]
    assert "Original human scope" in client.issues[0]["body"]


@pytest.mark.asyncio
async def test_skipped_action_consumes_reviewed_window(monkeypatch) -> None:
    legacy_pkg = package("LEGACY-7", legacyIssueNumbers=[7])
    other_pkg = package("RULE-NEW")
    legacy = issue(7, "Original human scope", title="Original title")
    data = baseline(legacy_pkg, other_pkg)
    plan = plan_reconciliation(data, [legacy], [])
    assert [action["kind"] for action in plan["actions"]] == ["update", "create"]
    protected = copy.deepcopy(legacy)
    protected["labels"].append("needs-human")
    client = FakeGitHubClient(data, [protected])
    install_client(monkeypatch, client)
    result = await apply_scope_plan(plan, False, 1)
    assert result["mutations"] == []
    assert client.created == []
    assert len(result["deferred"]) == 1
    assert result["deferred"][0]["packageId"] == "RULE-NEW"


@pytest.mark.asyncio
async def test_issuer_workflow_dry_run_returns_exact_plan(temporal_env, monkeypatch) -> None:
    data = baseline(package())
    client = FakeGitHubClient(data)
    install_client(monkeypatch, client)
    async with create_test_worker(
        temporal_env,
        workflows=[CnaIssuerWorkflow],
        activities=[fetch_scope_state, plan_scope_reconciliation, apply_scope_plan],
    ):
        handle = await temporal_env.client.start_workflow(
            "cna-issuer",
            {"dry_run": True},
            id="test-cna-issuer-scope-dry-run",
            task_queue="test-task-queue",
            execution_timeout=timedelta(seconds=10),
        )
        result = await asyncio.wait_for(handle.result(), timeout=15)
    assert result["gaps_found"] == 1
    assert result["actions"][0]["kind"] == "create"
    assert result["mutations"] == []
    assert result["filed"][0]["dry_run"] is True
    assert client.created == []
    assert any("zero GitHub mutations" in note for note in result["notes"])
