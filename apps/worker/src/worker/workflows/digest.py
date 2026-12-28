"""Board digest workflow: posts a periodic status summary to a dedicated issue."""

import os
from datetime import datetime, timezone

import mistralai.workflows as workflows
from mistralai.workflows import workflow

from worker.cna.models import BoardSnapshot
from worker.cna.board import parse_issue


DIGEST_ISSUE_TITLE = "Orchestrator board digest"


@workflows.activity()
async def fetch_digest_data() -> dict:
    from worker.cna.github import GitHubClient

    client = GitHubClient.from_env()
    tasks = await client.list_open_tasks()
    closed = await client.list_recent_closed_issues(since_days=7)
    prs = await client.list_open_prs()

    ready = [t for t in tasks if "status/ready" in t.labels and "status/blocked" not in t.labels]
    in_flight = [t for t in tasks if "status/in-flight" in t.labels]
    blocked = [t for t in tasks if "status/blocked" in t.labels or "needs-human" in t.labels]
    claimable = [
        t for t in ready
        if not any(l.startswith("depends/") for l in t.labels)
    ]

    by_track: dict[str, int] = {}
    for t in tasks:
        for label in t.labels:
            if label.startswith("track/"):
                track = label.replace("track/", "")
                by_track[track] = by_track.get(track, 0) + 1

    return {
        "ready": [{"number": t.number, "title": t.title} for t in ready],
        "claimable": [{"number": t.number, "title": t.title} for t in claimable],
        "in_flight": [{"number": t.number, "title": t.title} for t in in_flight],
        "blocked": [{"number": t.number, "title": t.title} for t in blocked],
        "closed_this_week": closed,
        "open_prs": prs,
        "by_track": by_track,
        "total_open": len(tasks),
    }


@workflows.activity()
async def post_digest(data: dict) -> str:
    from worker.cna.github import GitHubClient

    client = GitHubClient.from_env()
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    lines = [
        f"## Board digest — {now}",
        "",
        f"**Open issues:** {data['total_open']}  ",
        f"**Claimable now (ready, no deps):** {len(data['claimable'])}  ",
        f"**In flight:** {len(data['in_flight'])}  ",
        f"**Blocked / needs-human:** {len(data['blocked'])}  ",
        f"**Open PRs:** {len(data['open_prs'])}  ",
        f"**Closed this week:** {len(data['closed_this_week'])}",
        "",
        "### Claimable tasks",
    ]
    for t in data["claimable"][:10]:
        lines.append(f"- #{t['number']} {t['title']}")
    if len(data["claimable"]) > 10:
        lines.append(f"- ... and {len(data['claimable']) - 10} more")

    if data["in_flight"]:
        lines.append("")
        lines.append("### In flight")
        for t in data["in_flight"]:
            lines.append(f"- #{t['number']} {t['title']}")

    if data["blocked"]:
        lines.append("")
        lines.append("### Blocked / needs-human")
        for t in data["blocked"]:
            lines.append(f"- #{t['number']} {t['title']}")

    if data["open_prs"]:
        lines.append("")
        lines.append("### Open PRs")
        for pr in data["open_prs"]:
            draft = " (draft)" if pr["draft"] else ""
            lines.append(f"- PR #{pr['number']}{draft} {pr['title']}")

    if data["closed_this_week"]:
        lines.append("")
        lines.append("### Closed this week")
        for issue in data["closed_this_week"][:10]:
            lines.append(f"- #{issue['number']} {issue['title']}")

    lines.append("")
    lines.append("### Issues by track")
    for track, count in sorted(data["by_track"].items()):
        lines.append(f"- {track}: {count}")

    body = "\n".join(lines)

    # Find or create the digest issue. The digest issue must NOT have track/*
    # or status/ready labels — otherwise the orchestrator would claim it as a task.
    digest_issue = await client.find_open_issue_by_title(DIGEST_ISSUE_TITLE)
    if digest_issue is None:
        number = await client.create_issue(
            DIGEST_ISSUE_TITLE,
            "Auto-updated by the orchestrator digest workflow. Do not close.",
            ["auto-digest"],
        )
    else:
        number = digest_issue["number"]

    await client.comment_issue(number, body)
    return f"Posted digest to issue #{number}"


@workflows.workflow.define(name="cna-digest")
class CnaDigestWorkflow:
    @workflows.workflow.entrypoint
    async def run(self) -> str:
        data = await fetch_digest_data()
        return await post_digest(data)
