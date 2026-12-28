"""Task decomposition workflow: reads progress docs, detects gaps, files issues.

Deterministic and rule-based — no LLM judgment. Only creates issues for gaps
that are explicitly quantified in the progress docs and not already on the board.
Uses the `auto-decomposed` label to track what it has filed and avoid duplicates.
"""

import re
from datetime import datetime, timezone

import mistralai.workflows as workflows
from mistralai.workflows import workflow
from pydantic import BaseModel

from worker.cna.models import Task

AUTO_LABEL = "auto-decomposed"


class DecomposeInput(BaseModel):
    dry_run: bool = True


class DecomposeOutput(BaseModel):
    gaps_found: int
    filed: list[dict]
    notes: list[str]


@workflows.activity()
async def fetch_board_and_docs() -> dict:
    from worker.cna.github import GitHubClient

    client = GitHubClient.from_env()
    tasks = await client.list_open_tasks()
    closed = await client.list_closed_issue_numbers()

    docs = {}
    for path in [
        "docs/progress.md",
        "docs/mechanics-progress.md",
        "docs/rules-coverage.md",
    ]:
        try:
            docs[path] = await client.get_text_file(path)
        except Exception:
            docs[path] = ""

    return {
        "tasks": [t.model_dump() for t in tasks],
        "closed": sorted(closed),
        "docs": docs,
    }


def _parse_map_manifest(progress_md: str) -> dict[str, dict[str, int]]:
    """Extract the manifest table from progress.md.

    Looks for rows like: | A | 1,520 | 412 | 0 | 412 | 1,108 | 1 |
    Returns {section: {manifest, recorded, visual, classifier, missing}}.
    """
    sections = {}
    # Match table rows: | X | num | num | num | num | num | num |
    pattern = re.compile(
        r"\|\s*([A-E])\s*\|\s*([\d,]+)\s*\|\s*([\d,]+)\s*\|\s*([\d,]+)\s*\|\s*([\d,]+)\s*\|\s*([\d,]+)\s*\|"
    )
    for match in pattern.finditer(progress_md):
        section = match.group(1)
        sections[section] = {
            "manifest": int(match.group(2).replace(",", "")),
            "recorded": int(match.group(3).replace(",", "")),
            "visual": int(match.group(4).replace(",", "")),
            "classifier": int(match.group(5).replace(",", "")),
            "missing": int(match.group(6).replace(",", "")),
        }
    return sections


def _detect_map_gaps(data: dict) -> list[dict]:
    """Find map sections with large missing counts and no open section issue."""
    gaps = []
    progress_md = data["docs"].get("docs/progress.md", "")
    manifest = _parse_map_manifest(progress_md)
    open_tasks = data["tasks"]

    for section, counts in manifest.items():
        missing = counts.get("missing", 0)
        if missing < 200:
            continue

        track_label = f"track/map-section-{section.lower()}"
        # Check if any open issue already covers this section
        has_open = any(
            track_label in t.get("labels", [])
            or (
                f"Map {section}" in t.get("title", "")
                or f"Maps {section}" in t.get("title", "")
            )
            for t in open_tasks
        )
        if has_open:
            continue

        # Check if we already auto-created an issue for this section
        already_filed = any(
            AUTO_LABEL in t.get("labels", [])
            and track_label in t.get("labels", [])
            for t in open_tasks
        )
        if already_filed:
            continue

        gaps.append({
            "type": "map-terrain",
            "section": section,
            "track": f"map-section-{section.lower()}",
            "title": f"Map {section}: base terrain visual verification ({missing:,} missing)",
            "missing": missing,
            "recorded": counts.get("recorded", 0),
            "visual": counts.get("visual", 0),
            "priority": "high" if missing > 800 else "normal",
        })

    return gaps


def _detect_mechanics_gaps(data: dict) -> list[dict]:
    """Find rules marked 'Not implemented' in rules-coverage.md with no open issue."""
    gaps = []
    coverage_md = data["docs"].get("docs/rules-coverage.md", "")
    open_tasks = data["tasks"]

    # Find table rows with "Not implemented" status
    for line in coverage_md.split("\n"):
        if "Not implemented" not in line:
            continue
        if not line.startswith("|"):
            continue

        # Extract the rule area from the first column
        columns = [c.strip() for c in line.split("|")]
        if len(columns) < 3:
            continue
        rule_area = columns[1] if columns[0] == "" else columns[0]

        # Skip if an open mechanics issue already mentions this area
        area_key = rule_area.lower().replace(" ", "-")[:30]
        has_open = any(
            "track/mechanics" in t.get("labels", [])
            and area_key in t.get("title", "").lower().replace(" ", "-")
            for t in open_tasks
        )
        if has_open:
            continue

        gaps.append({
            "type": "mechanics",
            "track": "mechanics",
            "title": f"Implement {rule_area}",
            "rule_area": rule_area,
            "priority": "normal",
        })

    return gaps


@workflows.activity()
async def detect_gaps(data: dict) -> list[dict]:
    """Run all gap detectors and return combined results."""
    gaps = []
    gaps.extend(_detect_map_gaps(data))
    gaps.extend(_detect_mechanics_gaps(data))
    return gaps


@workflows.activity()
async def file_gap_issues(gaps: list[dict], dry_run: bool) -> list[dict]:
    """Create GitHub issues for detected gaps. Returns filed issue numbers."""
    from worker.cna.github import GitHubClient

    client = GitHubClient.from_env()
    filed = []

    for gap in gaps:
        labels = [
            f"track/{gap['track']}",
            "status/ready",
            f"priority/{gap.get('priority', 'normal')}",
            AUTO_LABEL,
        ]

        if gap["type"] == "map-terrain":
            section = gap["section"]
            body = f"""## Scope
Visually verify base terrain for Map {section}. Currently {gap['recorded']:,} recorded ({gap['visual']:,} visual), {gap['missing']:,} missing.

## Source
- Primary: S6.10 PDF {ord(section) - ord('A') + 1} (Map {section}), read visually against the TERRAIN KEY (S6.10 PDF 1)
- File: `src/scenario/map-terrain/section-{section.lower()}.ts`

## Method (follow the proven workflow from docs/progress.md)
1. **Download and render the source**: Fetch S6.10 from spigames.net, render Map {section} (PDF {ord(section) - ord('A') + 1}) and the TERRAIN KEY (PDF 1) at 150 DPI with `pdftoppm`.
2. **Generate classifier candidates**: Run `python3 scripts/hash-hex-tiles.py --section {section} --classify-all` to produce ranked candidates. Prioritize rare classes (rough, salt-marsh, coast) and low-confidence predictions.
3. **Verify with contextual crops**: For each candidate, crop ±160px around the hex at 3× upscale. Compare directly against the printed TERRAIN KEY. Do not rely on contact sheets alone — edge contamination causes false positives.
4. **Record with source attribution**: Add records to `src/scenario/map-terrain/section-{section.lower()}.ts` with `verification: 'visual-tile'`, the source PDF page, and notes describing the visual evidence.

## Acceptance criteria
- [ ] Read `docs/AUTOMATION.md`, `docs/progress.md`, and `docs/map-coordinate-system.md`
- [ ] Visually verify up to 50 hexes using high-zoom contextual crops (±160px, 3× upscale)
- [ ] Prioritize rare classes and classifier-uncertain predictions over bulk clear/sea
- [ ] Record in `src/scenario/map-terrain/section-{section.lower()}.ts` with `verification: 'visual-tile'`
- [ ] Update count assertions in `test/map-terrain.test.ts`
- [ ] Run `npm test`, `npm run typecheck`, `npm run build`
- [ ] Update `docs/progress.md` with the batch results

## File ownership
- Only edit: `src/scenario/map-terrain/section-{section.lower()}.ts`, `test/map-terrain.test.ts`, `docs/progress.md`

---
*Auto-filed by cna-decompose on {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}*
"""
        else:
            body = f"""## Scope
Implement {gap['rule_area']} per the rules coverage matrix.

## Acceptance criteria
- [ ] Read `docs/AUTOMATION.md` and `docs/NEXT-SESSION-PROMPT.md` section 4
- [ ] Implement with source attribution and tests
- [ ] Update `docs/rules-coverage.md` and `docs/mechanics-progress.md`
- [ ] Run `npm test`, `npm run typecheck`, `npm run build`

---
*Auto-filed by cna-decompose on {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}*
"""

        if dry_run:
            filed.append({"title": gap["title"], "labels": labels, "dry_run": True})
            continue

        number = await client.create_issue(gap["title"], body, labels)
        filed.append({"number": number, "title": gap["title"], "labels": labels})

    return filed


@workflows.workflow.define(name="cna-decompose")
class CnaDecomposeWorkflow:
    @workflows.workflow.entrypoint
    async def run(self, input: DecomposeInput) -> DecomposeOutput:
        data = await fetch_board_and_docs()
        gaps = await detect_gaps(data)

        if not gaps:
            return DecomposeOutput(
                gaps_found=0,
                filed=[],
                notes=["No gaps detected — board covers all quantified work"],
            )

        filed = await file_gap_issues(gaps, input.dry_run)
        return DecomposeOutput(
            gaps_found=len(gaps),
            filed=filed,
            notes=[
                f"dry_run={input.dry_run}",
                f"Detected {len(gaps)} gaps from progress docs",
            ],
        )
