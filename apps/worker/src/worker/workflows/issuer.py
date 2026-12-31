import json
import re

import mistralai.workflows as workflows
from pydantic import BaseModel, Field

from worker.cna.scope import (
    PROTECTED_LABELS,
    action_key,
    merge_desired_labels,
    open_pr_issue_numbers,
    plan_reconciliation,
    rebase_scope_body,
    scope_id_from_body,
)


class IssuerInput(BaseModel):
    dry_run: bool = True
    max_mutations: int = Field(default=20, ge=0, le=100)


class IssuerOutput(BaseModel):
    gaps_found: int
    filed: list[dict]
    hygiene_issues: list[str]
    notes: list[str]
    actions: list[dict] = []
    mutations: list[dict] = []
    deferred: list[dict] = []


def _normalise_issue(raw: dict) -> dict:
    return {
        "number": raw["number"],
        "title": raw.get("title") or "",
        "body": raw.get("body") or "",
        "labels": [
            label["name"] if isinstance(label, dict) else str(label)
            for label in raw.get("labels") or []
        ],
        "state": raw.get("state") or "open",
    }


async def _fetch_scope_state(client) -> dict:
    raw_baseline = await client.get_file_content("docs/scope-baseline.json")
    try:
        baseline = json.loads(raw_baseline)
    except json.JSONDecodeError as error:
        raise ValueError("docs/scope-baseline.json is not valid JSON") from error
    open_issues = await client.list_all_open_issues()
    closed_issues = await client.list_all_closed_issues()
    open_prs = await client.list_open_prs()
    return {
        "baseline": baseline,
        "issues": open_issues + closed_issues,
        "open_prs": open_prs,
    }


@workflows.activity()
async def fetch_scope_state() -> dict:
    from worker.cna.github import GitHubClient

    return await _fetch_scope_state(GitHubClient.from_env())


@workflows.activity()
async def plan_scope_reconciliation(data: dict) -> dict:
    return plan_reconciliation(data["baseline"], data["issues"], data["open_prs"])


@workflows.activity(retry_policy_max_attempts=1)
async def apply_scope_plan(
    plan: dict, dry_run: bool, max_mutations: int = 20
) -> dict:
    if dry_run:
        return {
            "mutations": [],
            "deferred": [],
            "notes": ["dry run: zero GitHub mutations"],
        }
    from worker.cna.github import GitHubClient

    client = GitHubClient.from_env()
    fresh = await _fetch_scope_state(client)
    fresh_plan = plan_reconciliation(
        fresh["baseline"], fresh["issues"], fresh["open_prs"]
    )
    fresh_keys = {action_key(action) for action in fresh_plan["actions"]}
    fresh_pr_issues = open_pr_issue_numbers(fresh["open_prs"])
    mutations: list[dict] = []
    deferred: list[dict] = []
    notes: list[str] = []

    for action in plan["actions"]:
        if len(mutations) >= max_mutations:
            deferred.append(action)
            continue
        if action_key(action) not in fresh_keys:
            notes.append(
                f"skipped stale {action['kind']} for {action['packageId']} "
                f"#{action.get('number', 'new')}"
            )
            continue
        if action["kind"] == "create":
            current_open = await client.list_all_open_issues()
            duplicate = False
            for raw in current_open:
                current = _normalise_issue(raw)
                try:
                    marker = scope_id_from_body(current["body"])
                except ValueError:
                    continue
                if marker == action["packageId"] or current["title"] == action["title"]:
                    duplicate = True
                    break
            if duplicate:
                notes.append(f"skipped duplicate create for {action['packageId']}")
                continue
            for label in action["labels"]:
                await client.ensure_label(label)
            number = await client.create_issue(
                action["title"], action["body"], action["labels"]
            )
            mutations.append(
                {
                    "kind": "create",
                    "packageId": action["packageId"],
                    "number": number,
                    "title": action["title"],
                }
            )
            continue

        raw_current = await client.get_issue(action["number"])
        current = _normalise_issue(raw_current)
        if current["state"] != "open":
            notes.append(f"skipped #{action['number']}: issue is not open")
            continue
        try:
            marker = scope_id_from_body(current["body"])
        except ValueError as error:
            notes.append(f"skipped #{action['number']}: {error}")
            continue
        expected_marker = (
            action["expectedMarker"]
            if "expectedMarker" in action
            else action["packageId"]
        )
        if action["kind"] == "update":
            expected_marker = action["packageId"]
        if marker != expected_marker:
            notes.append(
                f"skipped #{action['number']}: expected marker {expected_marker}, found {marker}"
            )
            continue
        protected_labels = set(PROTECTED_LABELS)
        if action["kind"] == "close":
            protected_labels.discard("status/review")
        protected = protected_labels & set(current["labels"])
        open_pr = await client.find_open_pr_for_issue(action["number"])
        if open_pr is not None:
            protected.add("open-pr")
        if action["number"] in fresh_pr_issues:
            protected.add("open-pr")
        if protected:
            notes.append(
                f"skipped #{action['number']}: protected by {sorted(protected)}"
            )
            continue
        if action["kind"] == "update":
            body = rebase_scope_body(action["body"], current["body"])
            labels = merge_desired_labels(current["labels"], action["labels"])
            title = action["title"]
            if current["title"] != action.get("previousTitle"):
                title = current["title"]
                notes.append(f"#{action['number']}: preserved concurrently edited title")
            for label in labels:
                await client.ensure_label(label)
            await client.update_issue(
                action["number"], title=title, body=body, labels=labels
            )
            mutations.append(
                {
                    "kind": "update",
                    "packageId": action["packageId"],
                    "number": action["number"],
                }
            )
            continue
        if action["kind"] == "close":
            await client.close_issue(
                action["number"],
                f"cna-issuer: {action['reason']}\n\n"
                f"Baseline revision: {plan['revision']}",
            )
            mutations.append(
                {
                    "kind": "close",
                    "packageId": action["packageId"],
                    "number": action["number"],
                    "reason": action["reason"],
                }
            )

    return {"mutations": mutations, "deferred": deferred, "notes": notes}


def board_hygiene_issues(raw_issues: list[dict]) -> list[str]:
    hygiene: list[str] = []
    for raw in raw_issues:
        issue = _normalise_issue(raw)
        if issue["state"] != "open":
            continue
        labels = issue["labels"]
        if any(label.startswith("track/") for label in labels) and not any(
            label.startswith("status/") for label in labels
        ):
            hygiene.append(
                f"#{issue['number']} '{issue['title']}': track label without status label"
            )
        label_dependencies = {
            label.split("/", 1)[1]
            for label in labels
            if label.startswith("depends/")
        }
        for dependency in re.findall(r"depends-on:\s*#(\d+)", issue["body"]):
            if dependency not in label_dependencies:
                hygiene.append(
                    f"#{issue['number']} '{issue['title']}': depends-on: #{dependency} "
                    "has no matching depends label"
                )
    return hygiene


@workflows.workflow.define(name="cna-issuer")
class CnaIssuerWorkflow:
    @workflows.workflow.entrypoint
    async def run(self, input: IssuerInput) -> IssuerOutput:
        data = await fetch_scope_state()
        plan = await plan_scope_reconciliation(data)
        applied = await apply_scope_plan(plan, input.dry_run, input.max_mutations)
        hygiene = board_hygiene_issues(data["issues"])
        notes = [
            f"dry_run={input.dry_run}",
            f"baseline revision={plan['revision']}",
            f"planned creates={plan['counts']['create']} updates={plan['counts']['update']} "
            f"closes={plan['counts']['close']}",
            f"applied mutations={len(applied['mutations'])}",
            f"deferred by mutation bound={len(applied['deferred'])}",
        ]
        notes.extend(plan["notes"])
        notes.extend(applied["notes"])
        notes.extend(f"hygiene: {issue}" for issue in hygiene)
        filed = [
            mutation for mutation in applied["mutations"] if mutation["kind"] == "create"
        ]
        if input.dry_run:
            filed = [
                {
                    "packageId": action["packageId"],
                    "title": action["title"],
                    "dry_run": True,
                }
                for action in plan["actions"]
                if action["kind"] == "create"
            ]
        return IssuerOutput(
            gaps_found=plan["counts"]["create"],
            filed=filed,
            hygiene_issues=hygiene,
            notes=notes,
            actions=plan["actions"],
            mutations=applied["mutations"],
            deferred=applied["deferred"],
        )
