import hashlib
import json
import re
from typing import Any

BASELINE_SCHEMA = "cna-scope-baseline-v1"
MARKER_PATTERN = re.compile(r"<!--\s*cna-scope-id:\s*([A-Z0-9][A-Z0-9-]*)\s*-->")
BLOCK_PATTERN = re.compile(
    r"<!--\s*cna-scope-id:.*?<!--\s*cna-scope-end\s*-->", re.DOTALL
)
REVISION_PATTERN = re.compile(r"<!--\s*cna-scope-revision:\s*([^\s]+)\s*-->")
FINGERPRINT_PATTERN = re.compile(r"<!--\s*cna-scope-fingerprint:\s*([0-9a-f]{64})\s*-->")
PR_REFERENCE_PATTERN = re.compile(r"\b(?:closes|refs)\s+#(\d+)\b", re.IGNORECASE)
MANAGED_LABEL_PREFIXES = ("track/", "priority/", "status/", "depends/")
ISSUE_STATUSES = {"ready", "blocked", "needs-human"}
NON_ISSUE_STATUSES = {
    "awaiting-source",
    "awaiting-decomposition",
    "complete",
    "reference-only",
    "retired",
}
PROTECTED_LABELS = {"needs-human", "status/in-flight", "status/review"}


def scope_ids(body: str) -> list[str]:
    return MARKER_PATTERN.findall(body or "")


def scope_id_from_body(body: str) -> str | None:
    markers = scope_ids(body)
    if not markers:
        return None
    if len(markers) != 1:
        raise ValueError("issue body must contain exactly one cna-scope-id marker")
    return markers[0]


def package_fingerprint(package: dict) -> str:
    fingerprint = (package.get("details") or {}).get("fingerprint")
    if isinstance(fingerprint, str) and re.fullmatch(r"[0-9a-f]{64}", fingerprint):
        return fingerprint
    canonical = json.dumps(package, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def scope_metadata(body: str) -> dict[str, str | None]:
    block = BLOCK_PATTERN.search(body or "")
    if block is None:
        return {"revision": None, "fingerprint": None}
    revision = REVISION_PATTERN.search(block.group(0))
    fingerprint = FINGERPRINT_PATTERN.search(block.group(0))
    return {
        "revision": revision.group(1) if revision else None,
        "fingerprint": fingerprint.group(1) if fingerprint else None,
    }


def render_scope_block(
    package: dict,
    revision: str,
    dependency_numbers: list[int] | None = None,
    effective_status: str | None = None,
) -> str:
    package_id = package["id"]
    fingerprint = package_fingerprint(package)
    status = effective_status or package["status"]
    lines = [
        f"<!-- cna-scope-id: {package_id} -->",
        f"<!-- cna-scope-revision: {revision} -->",
        f"<!-- cna-scope-fingerprint: {fingerprint} -->",
        "<!-- cna-scope-begin -->",
        "## Scope baseline",
        f"Package: `{package_id}`  ",
        f"Baseline status: `{package['status']}`  ",
        f"Issue status: `{status}`  ",
        f"Track: `{package['track']}`",
        "",
        "### Sources",
    ]
    for ref in package.get("sourceRefs") or []:
        page = ref.get("pdfPage")
        suffix = f" (PDF page {page})" if page is not None else ""
        lines.append(f"- {ref.get('reference', ref.get('sourceId', 'source'))}{suffix}")
    lines.extend(["", "### Acceptance criteria"])
    lines.extend(f"- [ ] {item}" for item in package.get("acceptance") or [])
    package_dependencies = package.get("dependsOn") or []
    legacy_dependencies = (package.get("details") or {}).get("legacyDependencyNumbers") or []
    dependency_numbers = sorted(set(dependency_numbers or []) | set(legacy_dependencies))
    if package_dependencies or dependency_numbers:
        lines.extend(["", "### Dependencies"])
        lines.extend(f"- Package: `{dependency}`" for dependency in package_dependencies)
        lines.extend(f"- depends-on: #{number}" for number in dependency_numbers)
    if package.get("coveredByIssueNumbers"):
        lines.extend(["", "### Existing coverage"])
        lines.extend(
            f"- Covered while open by #{number}" for number in package["coveredByIssueNumbers"]
        )
    lines.extend(
        [
            "",
            "### Closure",
            "Scope-linked pull requests use `Refs #<issue>`, not `Closes #<issue>`. "
            "Merging leaves this issue in `status/review`; only `cna-issuer` may close it "
            "after baseline completion evidence, explicit retirement, or proven replacement.",
            "<!-- cna-scope-end -->",
        ]
    )
    return "\n".join(lines)


def merge_scope_body(
    existing_body: str,
    package: dict,
    revision: str,
    dependency_numbers: list[int] | None = None,
    effective_status: str | None = None,
) -> str:
    block = render_scope_block(package, revision, dependency_numbers, effective_status)
    existing_body = existing_body or ""
    if scope_ids(existing_body):
        scope_id_from_body(existing_body)
        if BLOCK_PATTERN.search(existing_body) is None:
            raise ValueError("scope marker exists without a managed scope block")
        return BLOCK_PATTERN.sub(lambda _: block, existing_body, count=1)
    suffix = existing_body.strip()
    return block + ("\n\n" + suffix if suffix else "") + "\n"


def rebase_scope_body(action_body: str, current_body: str) -> str:
    action_block = BLOCK_PATTERN.search(action_body or "")
    if action_block is None:
        raise ValueError("planned body has no managed scope block")
    block = action_block.group(0)
    current_body = current_body or ""
    if scope_ids(current_body):
        scope_id_from_body(current_body)
        if BLOCK_PATTERN.search(current_body) is None:
            raise ValueError("current issue has a marker without a managed block")
        return BLOCK_PATTERN.sub(lambda _: block, current_body, count=1)
    suffix = current_body.strip()
    return block + ("\n\n" + suffix if suffix else "") + "\n"


def open_pr_issue_numbers(open_prs: list[dict]) -> set[int]:
    numbers: set[int] = set()
    for pr in open_prs:
        numbers.update(int(value) for value in PR_REFERENCE_PATTERN.findall(pr.get("body") or ""))
    return numbers


def protected_reasons(
    issue: dict, pr_issues: set[int], *, for_closure: bool = False
) -> list[str]:
    protected = set(PROTECTED_LABELS)
    if for_closure:
        protected.discard("status/review")
    reasons = sorted(protected & set(issue.get("labels") or []))
    if issue["number"] in pr_issues:
        reasons.append("open-pr")
    return reasons


def _managed_labels(
    package: dict, dependency_numbers: list[int], effective_status: str
) -> set[str]:
    labels = {
        f"track/{package['track']}",
        f"priority/{package.get('priority', 'normal')}",
    }
    if effective_status == "ready":
        labels.add("status/ready")
    else:
        labels.add("status/blocked")
    if effective_status == "needs-human" or package["status"] == "needs-human":
        labels.add("needs-human")
        labels.add("status/blocked")
        labels.discard("status/ready")
    labels.update(f"depends/{number}" for number in dependency_numbers)
    return labels


def desired_labels(
    package: dict,
    existing_labels: list[str],
    dependency_numbers: list[int] | None = None,
    effective_status: str | None = None,
) -> list[str]:
    preserved = {
        label
        for label in existing_labels
        if not label.startswith(MANAGED_LABEL_PREFIXES) and label != "auto-decomposed"
    }
    managed = _managed_labels(
        package, dependency_numbers or [], effective_status or package["status"]
    )
    return sorted(preserved | managed)


def merge_desired_labels(current_labels: list[str], planned_labels: list[str]) -> list[str]:
    preserved = {
        label
        for label in current_labels
        if not label.startswith(MANAGED_LABEL_PREFIXES) and label != "auto-decomposed"
    }
    managed = {
        label
        for label in planned_labels
        if label.startswith(MANAGED_LABEL_PREFIXES) or label == "needs-human"
    }
    return sorted(preserved | managed)


def validate_baseline(baseline: dict) -> list[dict]:
    if baseline.get("schema") != BASELINE_SCHEMA:
        raise ValueError(f"expected baseline schema {BASELINE_SCHEMA}")
    if not isinstance(baseline.get("revision"), str) or not baseline["revision"]:
        raise ValueError("baseline revision is required")
    packages = baseline.get("packages")
    if not isinstance(packages, list):
        raise ValueError("baseline packages must be an array")
    ids: set[str] = set()
    for package in packages:
        package_id = package.get("id")
        if not isinstance(package_id, str) or not package_id:
            raise ValueError("every baseline package requires an ID")
        if package_id in ids:
            raise ValueError(f"duplicate baseline package ID {package_id}")
        ids.add(package_id)
        if package.get("status") not in ISSUE_STATUSES | NON_ISSUE_STATUSES:
            raise ValueError(f"{package_id}: invalid status {package.get('status')}")
        for dependency in package.get("dependsOn") or []:
            if dependency not in ids and dependency not in {
                candidate.get("id") for candidate in packages
            }:
                raise ValueError(f"{package_id}: unknown dependency {dependency}")
    return packages


def _issue(issue: dict) -> dict:
    return {
        "number": issue["number"],
        "title": issue.get("title") or "",
        "body": issue.get("body") or "",
        "labels": list(issue.get("labels") or []),
        "state": issue.get("state") or "open",
    }


def _completion_proven(package: dict) -> bool:
    evidence = package.get("completionEvidence")
    return package.get("status") == "complete" and (
        isinstance(evidence, str) and bool(evidence.strip())
        or isinstance(evidence, dict) and any(bool(value) for value in evidence.values())
    )


def _reference_only(package: dict) -> bool:
    return package.get("status") == "reference-only"


def _replacement_proven(
    package: dict,
    packages: dict[str, dict],
    issues_by_scope: dict[str, list[dict]],
    seen: set[str] | None = None,
) -> bool:
    visited = set(seen or ())
    if package["id"] in visited:
        return False
    visited.add(package["id"])
    if _completion_proven(package) or _reference_only(package):
        return True
    if package.get("status") == "retired":
        retirement = package.get("retirement") or {}
        replacements = retirement.get("replacedBy") or []
        if not retirement.get("reason") or not replacements:
            return False
        return all(
            replacement in packages
            and _replacement_proven(
                packages[replacement], packages, issues_by_scope, visited
            )
            for replacement in replacements
        )
    if package.get("kind", "").endswith("-decomposition"):
        return False
    return bool(issues_by_scope.get(package["id"]))


def _dependency_state(
    package: dict,
    packages: dict[str, dict],
    open_issues_by_scope: dict[str, list[dict]],
    all_issues_by_scope: dict[str, list[dict]],
    open_issues: list[dict],
) -> tuple[list[int], list[str]]:
    numbers: list[int] = []
    unresolved: list[str] = []
    open_by_number = {issue["number"]: issue for issue in open_issues}
    for dependency_id in package.get("dependsOn") or []:
        dependency = packages[dependency_id]
        marked_open = open_issues_by_scope.get(dependency_id) or []
        if marked_open:
            numbers.append(marked_open[0]["number"])
            continue
        legacy_open = [
            open_by_number[number]
            for number in dependency.get("legacyIssueNumbers") or []
            if number in open_by_number
        ]
        if legacy_open:
            numbers.append(legacy_open[0]["number"])
            continue
        if _completion_proven(dependency) or _reference_only(dependency):
            continue
        if dependency.get("status") == "retired" and _replacement_proven(
            dependency, packages, all_issues_by_scope
        ):
            continue
        unresolved.append(dependency_id)
    legacy_numbers = (package.get("details") or {}).get("legacyDependencyNumbers") or []
    numbers.extend(legacy_numbers)
    return sorted(set(numbers)), unresolved


def _action_key(action: dict) -> tuple:
    return (
        action["kind"],
        action["packageId"],
        action.get("number"),
        action.get("closeReason"),
    )


def plan_reconciliation(
    baseline: dict, raw_issues: list[dict], open_prs: list[dict]
) -> dict:
    packages_list = validate_baseline(baseline)
    packages = {package["id"]: package for package in packages_list}
    issues = [_issue(issue) for issue in raw_issues]
    open_issues = [issue for issue in issues if issue["state"] == "open"]
    pr_issues = open_pr_issue_numbers(open_prs)
    open_issues_by_scope: dict[str, list[dict]] = {}
    all_issues_by_scope: dict[str, list[dict]] = {}
    notes: list[str] = []
    duplicate_scope_ids: set[str] = set()
    for issue in issues:
        try:
            marker = scope_id_from_body(issue["body"])
        except ValueError as error:
            notes.append(f"#{issue['number']}: {error}; left unchanged")
            continue
        if marker is None:
            continue
        target = open_issues_by_scope if issue["state"] == "open" else all_issues_by_scope
        target.setdefault(marker, []).append(issue)
        if issue["state"] == "open":
            all_issues_by_scope.setdefault(marker, []).append(issue)
    for marker, matching in open_issues_by_scope.items():
        if len(matching) > 1:
            duplicate_scope_ids.add(marker)
            notes.append(
                f"{marker}: duplicate open markers on "
                f"{sorted(issue['number'] for issue in matching)}; left unchanged"
            )
    actions: list[dict] = []
    covered_open = {
        number
        for package in packages_list
        for number in package.get("coveredByIssueNumbers") or []
        if any(issue["number"] == number for issue in open_issues)
    }
    handled_legacy: set[int] = set()
    creates_updates: list[dict] = []
    closes: list[dict] = []

    def add_update(issue: dict, package: dict, adopting: bool) -> None:
        number = issue["number"]
        reasons = protected_reasons(issue, pr_issues)
        if reasons:
            notes.append(f"#{number} {package['id']}: protected by {', '.join(reasons)}")
            return
        dependency_numbers, unresolved = _dependency_state(
            package, packages, open_issues_by_scope, all_issues_by_scope, open_issues
        )
        effective_status = package["status"]
        if effective_status == "ready" and unresolved:
            effective_status = "blocked"
        metadata = scope_metadata(issue["body"])
        revision = (
            metadata["revision"]
            if metadata["fingerprint"] == package_fingerprint(package)
            and metadata["revision"]
            else baseline["revision"]
        )
        try:
            body = merge_scope_body(
                issue["body"], package, revision, dependency_numbers, effective_status
            )
        except ValueError as error:
            notes.append(f"#{number} {package['id']}: {error}; left unchanged")
            return
        labels = desired_labels(
            package, issue["labels"], dependency_numbers, effective_status
        )
        title = issue["title"] if adopting or package["id"].startswith("LEGACY-") else package["title"]
        if (
            body == issue["body"]
            and labels == sorted(issue["labels"])
            and title == issue["title"]
        ):
            return
        creates_updates.append(
            {
                "kind": "update",
                "packageId": package["id"],
                "number": number,
                "expectedMarker": scope_id_from_body(issue["body"]),
                "title": title,
                "previousTitle": issue["title"],
                "body": body,
                "labels": labels,
                "reason": "adopt legacy mapping" if adopting else "synchronize baseline",
                "unresolvedDependencies": unresolved,
            }
        )

    def add_close(issue: dict, package: dict, close_reason: str, reason: str) -> None:
        reasons = protected_reasons(issue, pr_issues, for_closure=True)
        if reasons:
            notes.append(
                f"#{issue['number']} {package['id']}: closure protected by {', '.join(reasons)}"
            )
            return
        closes.append(
            {
                "kind": "close",
                "packageId": package["id"],
                "number": issue["number"],
                "expectedMarker": scope_id_from_body(issue["body"]),
                "closeReason": close_reason,
                "reason": reason,
            }
        )

    for package in sorted(packages_list, key=lambda item: item["id"]):
        package_id = package["id"]
        if package_id in duplicate_scope_ids:
            continue
        marked_open = open_issues_by_scope.get(package_id) or []
        legacy_open: list[dict] = []
        legacy_conflict = False
        for number in package.get("legacyIssueNumbers") or []:
            matching = [issue for issue in open_issues if issue["number"] == number]
            if not matching:
                continue
            issue = matching[0]
            handled_legacy.add(number)
            try:
                marker = scope_id_from_body(issue["body"])
            except ValueError:
                legacy_conflict = True
                continue
            if marker is not None and marker != package_id:
                notes.append(f"#{number}: mapped to {package_id} but marked {marker}; left unchanged")
                legacy_conflict = True
            elif marker is None:
                legacy_open.append(issue)
        if legacy_conflict:
            continue
        if marked_open:
            issue = marked_open[0]
            if _completion_proven(package):
                add_close(issue, package, "complete", "baseline completion evidence is present")
            elif _reference_only(package):
                add_close(issue, package, "reference-only", "baseline explicitly requires no implementation issue")
            elif package["status"] == "retired":
                if _replacement_proven(package, packages, all_issues_by_scope):
                    add_close(issue, package, "retired", "baseline retirement and replacement proof are present")
                else:
                    notes.append(f"#{issue['number']} {package_id}: retirement proof incomplete")
            elif package["status"] in ISSUE_STATUSES:
                add_update(issue, package, adopting=False)
            else:
                notes.append(f"#{issue['number']} {package_id}: awaiting structured evidence; left open")
            continue
        if package.get("legacyIssueNumbers"):
            if len(legacy_open) > 1:
                notes.append(f"{package_id}: multiple legacy mappings are open; adoption skipped")
            elif legacy_open:
                issue = legacy_open[0]
                if _completion_proven(package):
                    add_close(issue, package, "complete", "baseline completion evidence is present")
                elif package["status"] in ISSUE_STATUSES:
                    add_update(issue, package, adopting=True)
            continue
        covering = set(package.get("coveredByIssueNumbers") or []) & covered_open
        if covering:
            notes.append(f"{package_id}: covered by open {sorted(covering)}; no duplicate created")
            continue
        if all_issues_by_scope.get(package_id):
            notes.append(f"{package_id}: closed marked issue exists; not reopened or duplicated")
            continue
        if package["status"] not in ISSUE_STATUSES:
            continue
        title_matches = [issue for issue in open_issues if issue["title"] == package["title"]]
        if title_matches:
            notes.append(
                f"{package_id}: unmarked issue #{title_matches[0]['number']} has the same title; adoption skipped"
            )
            continue
        dependency_numbers, unresolved = _dependency_state(
            package, packages, open_issues_by_scope, all_issues_by_scope, open_issues
        )
        effective_status = package["status"]
        if effective_status == "ready" and unresolved:
            effective_status = "blocked"
        body = merge_scope_body("", package, baseline["revision"], dependency_numbers, effective_status)
        labels = desired_labels(package, [], dependency_numbers, effective_status)
        creates_updates.append(
            {
                "kind": "create",
                "packageId": package_id,
                "title": package["title"],
                "body": body,
                "labels": labels,
                "reason": "file baseline package",
                "unresolvedDependencies": unresolved,
            }
        )

    for package in sorted(packages_list, key=lambda item: item["id"]):
        replaced_numbers = package.get("replacesIssueNumbers") or []
        if not replaced_numbers:
            continue
        if not _replacement_proven(package, packages, all_issues_by_scope):
            notes.append(f"{package['id']}: replacement proof incomplete; legacy issues left open")
            continue
        for number in replaced_numbers:
            if number in handled_legacy:
                continue
            matching = [issue for issue in open_issues if issue["number"] == number]
            if not matching:
                continue
            issue = matching[0]
            try:
                marker = scope_id_from_body(issue["body"])
            except ValueError:
                notes.append(f"#{number}: duplicate scope markers; replacement closure skipped")
                continue
            if marker is not None and marker != package["id"]:
                notes.append(f"#{number}: marked {marker}; replacement closure skipped")
                continue
            add_close(
                issue,
                package,
                "replacement",
                f"proven replacement by {package['id']}",
            )

    known_markers = set(packages)
    for marker, matching in open_issues_by_scope.items():
        if marker not in known_markers:
            notes.append(
                f"{marker}: open issue(s) {sorted(issue['number'] for issue in matching)} "
                "are absent from the baseline; left unchanged"
            )
    actions = creates_updates + sorted(closes, key=lambda action: action["number"])
    return {
        "revision": baseline["revision"],
        "actions": actions,
        "notes": notes,
        "counts": {
            "create": sum(action["kind"] == "create" for action in actions),
            "update": sum(action["kind"] == "update" for action in actions),
            "close": sum(action["kind"] == "close" for action in actions),
        },
    }


def action_key(action: dict) -> tuple:
    return _action_key(action)
