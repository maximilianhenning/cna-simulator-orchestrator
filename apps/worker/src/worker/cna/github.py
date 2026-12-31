import base64
import json
import os

import httpx

from .board import parse_issue
from .models import MergeOutcome, PrView, Task

API_ORIGIN = "https://api.github.com"
DEFAULT_REPO = "maximilianhenning/cna-simulator"
SUCCESS_CONCLUSIONS = {"success", "neutral", "skipped"}


class GitHubError(RuntimeError):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"github api {status}: {message}")
        self.status = status


class GitHubClient:
    def __init__(
        self,
        token: str,
        repo: str = DEFAULT_REPO,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.repo = repo
        self.http = httpx.AsyncClient(
            base_url=API_ORIGIN,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
            transport=transport,
            follow_redirects=True,
            timeout=60,
        )

    @classmethod
    def from_env(cls) -> "GitHubClient":
        return cls(
            token=os.environ["CNA_GITHUB_TOKEN"],
            repo=os.environ.get("CNA_REPO", DEFAULT_REPO),
        )

    async def _request(self, method: str, path: str, **kwargs) -> httpx.Response:
        response = await self.http.request(method, path, **kwargs)
        if response.status_code >= 400:
            raise GitHubError(response.status_code, response.text[:500])
        return response

    async def _request_paginated(
        self, path: str, params: dict | None = None, per_page: int = 100
    ) -> list[dict]:
        """GET all pages of a list endpoint. GitHub caps per_page at 100."""
        results: list[dict] = []
        page = 1
        while True:
            page_params = {**(params or {}), "per_page": per_page, "page": page}
            response = await self._request("GET", path, params=page_params)
            items = response.json()
            if not items:
                break
            results.extend(items)
            if len(items) < per_page:
                break
            page += 1
        return results

    async def list_all_open_issues(self) -> list[dict]:
        """List all open issues (not PRs), including those without track labels."""
        raws = await self._request_paginated(
            f"/repos/{self.repo}/issues", params={"state": "open"}
        )
        return [
            {
                "number": raw["number"],
                "title": raw.get("title", ""),
                "body": raw.get("body") or "",
                "labels": [l["name"] for l in raw.get("labels", [])],
                "state": raw.get("state", "open"),
            }
            for raw in raws
            if "pull_request" not in raw
        ]

    async def list_all_closed_issues(self) -> list[dict]:
        raws = await self._request_paginated(
            f"/repos/{self.repo}/issues", params={"state": "closed"}
        )
        return [
            {
                "number": raw["number"],
                "title": raw.get("title", ""),
                "body": raw.get("body") or "",
                "labels": [label["name"] for label in raw.get("labels", [])],
                "state": "closed",
            }
            for raw in raws
            if "pull_request" not in raw
        ]

    async def list_open_tasks(self) -> list[Task]:
        raws = await self._request_paginated(
            f"/repos/{self.repo}/issues", params={"state": "open"}
        )
        tasks = (parse_issue(raw) for raw in raws)
        return [task for task in tasks if task is not None]

    async def list_closed_issue_numbers(self) -> set[int]:
        raws = await self._request_paginated(
            f"/repos/{self.repo}/issues", params={"state": "closed"}
        )
        return {raw["number"] for raw in raws}

    async def add_label(self, issue_number: int, label: str) -> None:
        await self._request(
            "POST",
            f"/repos/{self.repo}/issues/{issue_number}/labels",
            json={"labels": [label]},
        )

    async def remove_label(self, issue_number: int, label: str) -> None:
        from urllib.parse import quote

        await self._request(
            "DELETE",
            f"/repos/{self.repo}/issues/{issue_number}/labels/{quote(label, safe='')}",
        )

    async def comment_issue(self, issue_number: int, body: str) -> None:
        await self._request(
            "POST", f"/repos/{self.repo}/issues/{issue_number}/comments", json={"body": body}
        )

    async def create_issue(
        self, title: str, body: str, labels: list[str]
    ) -> int:
        response = await self._request(
            "POST",
            f"/repos/{self.repo}/issues",
            json={"title": title, "body": body, "labels": labels},
        )
        return response.json()["number"]

    async def update_issue(
        self,
        number: int,
        *,
        title: str | None = None,
        body: str | None = None,
        labels: list[str] | None = None,
        state: str | None = None,
    ) -> None:
        payload = {
            key: value
            for key, value in {
                "title": title,
                "body": body,
                "labels": labels,
                "state": state,
            }.items()
            if value is not None
        }
        await self._request(
            "PATCH", f"/repos/{self.repo}/issues/{number}", json=payload
        )

    async def close_issue(self, number: int, reason: str) -> None:
        await self.update_issue(number, state="closed")
        await self.comment_issue(number, reason)

    async def ensure_label(self, label: str) -> None:
        from urllib.parse import quote

        path = f"/repos/{self.repo}/labels/{quote(label, safe='')}"
        try:
            await self._request("GET", path)
            return
        except GitHubError as error:
            if error.status != 404:
                raise
        await self._request(
            "POST",
            f"/repos/{self.repo}/labels",
            json={"name": label, "color": "ededed"},
        )

    async def list_recent_closed_issues(self, since_days: int = 7) -> list[dict]:
        from datetime import datetime, timedelta, timezone

        since = (datetime.now(timezone.utc) - timedelta(days=since_days)).strftime("%Y-%m-%dT%H:%M:%SZ")
        raws = await self._request_paginated(
            f"/repos/{self.repo}/issues",
            params={"state": "closed", "since": since},
        )
        return [
            {"number": raw["number"], "title": raw["title"]}
            for raw in raws
            if "pull_request" not in raw
        ]

    async def list_open_prs(self) -> list[dict]:
        raws = await self._request_paginated(
            f"/repos/{self.repo}/pulls", params={"state": "open"}
        )
        return [
            {
                "number": raw["number"],
                "title": raw["title"],
                "body": raw.get("body") or "",
                "head": raw["head"]["ref"],
                "draft": raw.get("draft", False),
            }
            for raw in raws
        ]

    async def get_file_content(self, path: str, ref: str = "main") -> str:
        """Get the text content of a file at a specific ref."""
        response = await self._request(
            "GET",
            f"/repos/{self.repo}/contents/{path}",
            params={"ref": ref},
        )
        return base64.b64decode(response.json()["content"]).decode()

    async def fetch_ownership(self) -> tuple[dict[str, list[str]], str]:
        raw = await self.get_file_content("docs/automation/ownership.json")
        return json.loads(raw), raw

    async def head_sha(self, ref: str = "main") -> str:
        response = await self._request("GET", f"/repos/{self.repo}/git/ref/heads/{ref}")
        return response.json()["object"]["sha"]

    async def create_branch(self, branch: str, sha: str) -> None:
        try:
            await self._request(
                "POST",
                f"/repos/{self.repo}/git/refs",
                json={"ref": f"refs/heads/{branch}", "sha": sha},
            )
        except GitHubError as error:
            if error.status != 422:
                raise

    async def put_file(self, branch: str, path: str, content: str, message: str) -> None:
        sha = None
        try:
            existing = (
                await self._request(
                    "GET", f"/repos/{self.repo}/contents/{path}", params={"ref": branch}
                )
            ).json()
            sha = existing.get("sha")
        except GitHubError as error:
            if error.status != 404:
                raise
        payload: dict = {
            "message": message,
            "content": base64.b64encode(content.encode()).decode(),
            "branch": branch,
        }
        if sha is not None:
            payload["sha"] = sha
        await self._request("PUT", f"/repos/{self.repo}/contents/{path}", json=payload)

    async def delete_file(self, branch: str, path: str, message: str) -> None:
        existing = (
            await self._request(
                "GET", f"/repos/{self.repo}/contents/{path}", params={"ref": branch}
            )
        ).json()
        await self._request(
            "DELETE",
            f"/repos/{self.repo}/contents/{path}",
            json={"message": message, "sha": existing["sha"], "branch": branch},
        )

    async def find_open_pr(self, branch: str) -> dict | None:
        owner = self.repo.split("/")[0]
        response = await self._request(
            "GET",
            f"/repos/{self.repo}/pulls",
            params={"state": "open", "head": f"{owner}:{branch}"},
        )
        rows = response.json()
        return rows[0] if rows else None

    async def find_open_pr_for_issue(self, issue_number: int) -> dict | None:
        """Find an open PR that references an issue via Closes or Refs."""
        raws = await self._request_paginated(
            f"/repos/{self.repo}/pulls", params={"state": "open"}
        )
        import re
        for raw in raws:
            body = raw.get("body") or ""
            if re.search(rf"\b(?:[Cc]loses|[Rr]efs)\s+#{issue_number}\b", body):
                return raw
        return None

    async def fetch_pr_changes(self, pr_number: int) -> dict:
        """Fetch the changed files and metadata for a PR, for resume context."""
        pr = await self.get_pr(pr_number)
        files = await self.get_pr_files(pr_number)
        return {
            "pr_number": pr_number,
            "branch": pr["head"]["ref"],
            "title": pr.get("title", ""),
            "body": pr.get("body") or "",
            "files": [f["filename"] for f in files],
            "head_sha": pr["head"]["sha"],
        }

    async def create_pr(self, branch: str, title: str, body: str) -> dict:
        response = await self._request(
            "POST",
            f"/repos/{self.repo}/pulls",
            json={"head": branch, "base": "main", "title": title, "body": body},
        )
        return response.json()

    async def find_open_issue_by_title(self, title: str) -> dict | None:
        """Find an open issue (not PR) by exact title. Searches all issues, not just tasks."""
        raws = await self._request_paginated(
            f"/repos/{self.repo}/issues", params={"state": "open"}
        )
        for raw in raws:
            if "pull_request" in raw:
                continue
            if raw.get("title") == title:
                return {"number": raw["number"], "title": raw["title"]}
        return None

    async def get_issue(self, number: int) -> dict:
        """Get a single issue by number."""
        response = await self._request(
            "GET", f"/repos/{self.repo}/issues/{number}"
        )
        return response.json()

    async def get_pr(self, number: int) -> dict:
        """Get a single PR by number."""
        response = await self._request(
            "GET", f"/repos/{self.repo}/pulls/{number}"
        )
        return response.json()

    async def get_pr_files(self, number: int) -> list[dict]:
        """Get the files changed in a PR."""
        return await self._request_paginated(
            f"/repos/{self.repo}/pulls/{number}/files"
        )

    async def get_issue_comments(self, number: int) -> list[dict]:
        """Get comments on an issue."""
        raws = await self._request_paginated(
            f"/repos/{self.repo}/issues/{number}/comments"
        )
        return [
            {"body": raw.get("body", ""), "user": raw.get("user", {}).get("login", "")}
            for raw in raws
        ]

    async def replace_labels(self, number: int, labels: list[str]) -> None:
        """Atomically replace all labels on an issue. Avoids race conditions."""
        await self._request(
            "PUT",
            f"/repos/{self.repo}/issues/{number}/labels",
            json={"labels": labels},
        )

    async def list_branches(self, prefix: str = "") -> list[str]:
        """List branch names, optionally filtered by prefix."""
        raws = await self._request_paginated(f"/repos/{self.repo}/branches")
        names = [raw["name"] for raw in raws]
        if prefix:
            names = [n for n in names if n.startswith(prefix)]
        return names

    async def delete_branch(self, branch: str) -> None:
        """Delete a branch."""
        from urllib.parse import quote

        await self._request(
            "DELETE",
            f"/repos/{self.repo}/git/refs/heads/{quote(branch, safe='')}",
        )

    async def branch_has_unique_commits(self, branch: str, base: str = "main") -> bool:
        """Check if a branch has commits not on the base branch.

        Uses the compare API. Returns True if the branch is ahead or diverged
        (has unique commits), False if identical or behind (fully merged).
        Raises on API error — callers should treat errors as 'has unique commits'
        to avoid deleting unmerged work.
        """
        from urllib.parse import quote

        response = await self._request(
            "GET",
            f"/repos/{self.repo}/compare/{quote(base, safe='')}...{quote(branch, safe='')}",
        )
        status = response.json().get("status", "")
        # "identical" and "behind" mean no unique commits on the branch.
        # "ahead" and "diverged" mean the branch has unique commits.
        return status in ("ahead", "diverged")

    async def get_pr_view(self, number: int) -> PrView:
        pr = (
            await self._request("GET", f"/repos/{self.repo}/pulls/{number}")
        ).json()
        files = await self._request_paginated(
            f"/repos/{self.repo}/pulls/{number}/files"
        )
        head_sha = pr["head"]["sha"]
        checks = (
            await self._request(
                "GET",
                f"/repos/{self.repo}/commits/{head_sha}/check-runs",
                params={"per_page": 100},
            )
        ).json()
        runs = checks.get("check_runs", [])
        # Empty runs means CI hasn't started yet — treat as pending, not failing.
        pending = len(runs) == 0 or any(run["status"] != "completed" for run in runs)
        passing = (
            bool(runs)
            and not pending
            and all(run["conclusion"] in SUCCESS_CONCLUSIONS for run in runs)
        )
        return PrView(
            number=number,
            state=pr["state"],
            merged=bool(pr.get("merged_at")),
            head_sha=head_sha,
            checks_passing=passing,
            checks_pending=pending,
            mergeable=pr.get("mergeable_state", "UNKNOWN"),
            labels=[label["name"] for label in pr.get("labels", [])],
            files=[raw["filename"] for raw in files],
        )

    async def close_pr(self, number: int, comment: str) -> None:
        await self.comment_issue(number, comment)
        await self._request(
            "PATCH",
            f"/repos/{self.repo}/pulls/{number}",
            json={"state": "closed"},
        )

    async def list_issues_with_label(self, label: str, state: str = "all") -> list[dict]:
        raws = await self._request_paginated(
            f"/repos/{self.repo}/issues",
            params={"state": state, "labels": label},
        )
        return [
            {
                "number": raw["number"],
                "state": raw["state"],
                "title": raw.get("title", ""),
                "labels": [l["name"] for l in raw.get("labels", [])],
                "is_pr": "pull_request" in raw,
            }
            for raw in raws
        ]

    async def merge_pr(self, number: int, expected_head_sha: str) -> MergeOutcome:
        pr = (
            await self._request("GET", f"/repos/{self.repo}/pulls/{number}")
        ).json()
        if pr.get("merged_at"):
            return MergeOutcome(pr_number=number, merged=True, reason="already merged")
        try:
            await self._request(
                "PUT",
                f"/repos/{self.repo}/pulls/{number}/merge",
                json={"merge_method": "squash", "sha": expected_head_sha},
            )
        except GitHubError as error:
            return MergeOutcome(pr_number=number, merged=False, reason=f"merge refused: {error}")
        return MergeOutcome(pr_number=number, merged=True, reason="squash merged")
