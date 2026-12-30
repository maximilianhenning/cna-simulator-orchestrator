import re

from .models import MergeDecision, PrView

HOLD_LABELS = {"needs-human", "status/blocked"}
CONFLICT_STATES = {"CONFLICTING", "DIRTY"}

FORBIDDEN_EXTENSIONS = re.compile(
    r"\.(?:pdf|png|jpe?g|gif|webp|pyc|zip|tar|gz|exe|bin|woff2?|ttf|otf)$",
    re.IGNORECASE,
)
FORBIDDEN_SEGMENTS = {
    ".cache", ".git", "node_modules", "dist", "coverage", "__pycache__",
}
FORBIDDEN_PATH_PREFIXES = ("docs/sources/pages/",)


def check_file_safety(files: list[dict]) -> list[str]:
    """Path-based safety checks for PR-changed files. Returns list of issues.

    Catches binary artifacts, ephemeral/build directories, and committed source
    page images — none of which should ever enter the repo. Ported from the
    legacy scripts/validate-worker-change.mjs guards that were lost when the
    orchestrator moved to Python.
    """
    issues: list[str] = []
    for f in files:
        path = f.get("filename", "")
        if not path:
            continue
        bad_segments = set(path.split("/")) & FORBIDDEN_SEGMENTS
        if bad_segments:
            issues.append(
                f"{path} is in a forbidden directory: {sorted(bad_segments)}"
            )
        if FORBIDDEN_EXTENSIONS.search(path):
            issues.append(f"{path} is a forbidden binary/artifact file type")
        if any(path.startswith(p) for p in FORBIDDEN_PATH_PREFIXES):
            issues.append(
                f"{path} commits source page images (prohibited by provenance policy)"
            )
    return issues


def _is_owned(path: str, prefixes: list[str]) -> bool:
    return any(
        path == prefix or path.startswith(prefix.rstrip("/") + "/") for prefix in prefixes
    )


def evaluate_merge(
    pr: PrView, track: str, ownership: dict[str, list[str]]
) -> MergeDecision:
    if pr.merged:
        return MergeDecision(approved=False, reason="already merged")
    if pr.state != "open":
        return MergeDecision(approved=False, reason=f"pr state is {pr.state}")
    if pr.mergeable in CONFLICT_STATES:
        return MergeDecision(approved=False, reason="merge conflict")
    if any(label in HOLD_LABELS for label in pr.labels):
        return MergeDecision(approved=False, reason="human review required")
    if pr.checks_pending:
        return MergeDecision(approved=False, reason="checks pending")
    if not pr.checks_passing:
        return MergeDecision(approved=False, reason="checks failing or absent")
    owned = ownership.get(track, []) + ownership.get("shared", [])
    if track.startswith("map"):
        owned += ownership.get("map-shared", [])
    outside = [path for path in pr.files if not _is_owned(path, owned)]
    if outside:
        return MergeDecision(
            approved=False, reason=f"files outside track ownership: {outside}"
        )
    return MergeDecision(
        approved=True, reason="checks green and files within track ownership"
    )
