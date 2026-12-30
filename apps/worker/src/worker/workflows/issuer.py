"""Issue issuer: files new issues for detected gaps and checks board hygiene.

Deterministic and rule-based — no LLM judgment. Two responsibilities:
1. Gap detection: creates issues for gaps explicitly quantified in progress
   docs and not already on the board. Uses the `auto-decomposed` label to
   track what it has filed and avoid duplicates.
2. Board hygiene: detects issues with missing status labels and body-only
   dependencies that are invisible on the GitHub board view.
"""

import re
from datetime import datetime, timezone

import mistralai.workflows as workflows
from mistralai.workflows import workflow
from pydantic import BaseModel

from worker.cna.models import Task

AUTO_LABEL = "auto-decomposed"


class IssuerInput(BaseModel):
    dry_run: bool = True


class IssuerOutput(BaseModel):
    gaps_found: int
    filed: list[dict]
    hygiene_issues: list[str]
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
            docs[path] = await client.get_file_content(path)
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


def _detect_data_gaps(data: dict) -> list[dict]:
    """Find data/chart transcription gaps in rules-coverage.md.

    Looks for table rows mentioning data files, charts, or CRTs that are
    marked as pending/in-progress and have no open data issue covering them.
    Returns gaps grouped by category for batch filing.
    """
    gaps = []
    coverage_md = data["docs"].get("docs/rules-coverage.md", "")
    open_tasks = data["tasks"]

    # Keywords that indicate a data/chart transcription task
    data_keywords = ["transcribe", "chart", "crt", "data ", "table"]

    for line in coverage_md.split("\n"):
        if not line.startswith("|"):
            continue
        line_lower = line.lower()
        if not any(kw in line_lower for kw in data_keywords):
            continue
        # Skip rows that are fully implemented
        if "not implemented" in line_lower:
            continue  # These are mechanics gaps, handled elsewhere

        columns = [c.strip() for c in line.split("|")]
        if len(columns) < 3:
            continue
        rule_area = columns[1] if columns[0] == "" else columns[0]

        # Categorize by chart type for batching
        category = "general"
        area_lower = rule_area.lower()
        if "crt" in area_lower or "combat" in area_lower or "barrage" in area_lower or "anti-armor" in area_lower or "close assault" in area_lower:
            category = "combat-crts"
        elif "oa" in area_lower or "order of battle" in area_lower or "organization" in area_lower:
            category = "oa-charts"
        elif "counter" in area_lower or "characteristic" in area_lower:
            category = "counter-charts"

        # Check if an open data issue already covers this category
        has_open = any(
            "track/data" in t.get("labels", [])
            and category.replace("-", " ") in t.get("title", "").lower()
            for t in open_tasks
        )
        if has_open:
            continue

        gaps.append({
            "type": "data",
            "track": "data",
            "category": category,
            "title": f"Data: transcribe {category.replace('-', ' ')} charts",
            "rule_area": rule_area,
            "priority": "normal",
        })

    return gaps


def _batch_gaps(gaps: list[dict]) -> list[dict]:
    """Group related gaps into small batches (max 2 areas per issue).

    Large batches caused worker timeouts — keep tasks small enough to
    complete within the 120-minute activity window. Map and mechanics
    gaps are kept individual.
    """
    result: list[dict] = []
    batches: dict[str, list[dict]] = {}

    for gap in gaps:
        if gap["type"] == "data":
            category = gap.get("category", "general")
            batches.setdefault(category, []).append(gap)
        else:
            result.append(gap)

    for category, group in batches.items():
        for i in range(0, len(group), 2):
            chunk = group[i:i + 2]
            if len(chunk) == 1:
                result.append(chunk[0])
            else:
                merged = chunk[0].copy()
                merged["rule_area"] = ", ".join(g["rule_area"] for g in chunk)
                result.append(merged)

    return result


@workflows.activity()
async def detect_gaps(data: dict) -> list[dict]:
    """Run all gap detectors, batch related gaps, and return combined results."""
    gaps = []
    gaps.extend(_detect_map_gaps(data))
    gaps.extend(_detect_mechanics_gaps(data))
    gaps.extend(_detect_data_gaps(data))
    return _batch_gaps(gaps)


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
- S1 PDF page {188 + ord(section) - ord('A')} (Map {section}); TERRAIN KEY on page 188. The seed hook pre-renders these into `.cache/sources/`; render from the PDF if missing (page images are not committed to the repo).
- File: `src/scenario/map-terrain/section-{section.lower()}.ts`

## Method (follow the proven workflow from docs/progress.md)
1. **Source setup**: Needed pages are pre-rendered into `.cache/sources/` by the seed hook. If a page is missing, download the S1 PDF and render it at 150 DPI into `.cache/sources/`.
2. **Generate classifier candidates**: Run `python3 scripts/hash-hex-tiles.py --section {section} --classify-all` to produce ranked candidates. Prioritize rare classes (rough, salt-marsh, coast) and low-confidence predictions.
3. **Verify with contextual crops**: For each candidate, crop ±160px around the hex at 3× upscale. Compare directly against the printed TERRAIN KEY. Do not rely on contact sheets alone — edge contamination causes false positives.
4. **Record with source attribution**: Add records to `src/scenario/map-terrain/section-{section.lower()}.ts` with `verification: 'visual-tile'`, the source PDF page, and notes describing the visual evidence.

## Acceptance criteria
- [ ] Read `docs/AUTOMATION.md`, `docs/progress.md`, and `docs/map-coordinate-system.md`
- [ ] Visually verify up to 20 hexes using high-zoom contextual crops (±160px, 3× upscale)
- [ ] Prioritize rare classes and classifier-uncertain predictions over bulk clear/sea
- [ ] Record in `src/scenario/map-terrain/section-{section.lower()}.ts` with `verification: 'visual-tile'`
- [ ] Update count assertions in `test/map-terrain/section-{section.lower()}.test.ts`
- [ ] Run `npm test`, `npm run typecheck`, `npm run build`
- [ ] Update `docs/progress.md` with the batch results

## File ownership
- Only edit: `src/scenario/map-terrain/section-{section.lower()}.ts`, `test/map-terrain/section-{section.lower()}.test.ts`, `docs/progress.md`

---
*Auto-filed by cna-issuer on {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}*
"""
        elif gap["type"] == "data":
            body = f"""## Scope
Transcribe {gap.get('category', 'general').replace('-', ' ')} from source PDFs.
Areas: {gap['rule_area']}

**Scope cap**: Transcribe at most ONE chart or one bounded row range (~10 rows) in this issue. If more work remains in the named areas, record it in the PR body as a follow-up — do not expand this task. Tasks that exceed the 120-minute worker window are the top cause of failed runs.

## Method
1. Pre-rendered chart pages (S1 PDF 96-111) are in `.cache/sources/`. Render additional pages as needed.
2. Read charts at 150 DPI minimum. Cross-reference duplicate printings (S1 vs S6.x).
3. Record values EXACTLY as printed, including footnote markers.
4. Add records to the appropriate file in `src/scenario/` or `src/scenario/charts/`.
5. Update count assertions in matching test files.

## Acceptance criteria
- [ ] Read `docs/AUTOMATION.md` and `docs/rules-coverage.md`
- [ ] Transcribe the bounded scope above with source attribution (PDF page, chart ID)
- [ ] Update count assertions in test files
- [ ] Run `npm test`, `npm run typecheck`, `npm run build` — all must pass
- [ ] Update `docs/rules-coverage.md`
- [ ] If scope remains, note the follow-up range in the PR body

---
*Auto-filed by cna-issuer on {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}*
"""
        else:
            body = f"""## Scope
Implement {gap['rule_area']} per the rules coverage matrix.

**Scope cap**: Implement the smallest complete increment — one sub-mechanic with its tests. If the case has multiple parts (costs, endpoints, state changes, engine integration), implement one part per PR and record the remaining parts in the PR body. Tasks that exceed the 120-minute worker window are the top cause of failed runs.

## Acceptance criteria
- [ ] Read `docs/AUTOMATION.md` and `docs/NEXT-SESSION-PROMPT.md` section 4
- [ ] Implement the bounded increment above with source attribution and tests
- [ ] Update `docs/rules-coverage.md` and `docs/mechanics-progress.md`
- [ ] Run `npm test`, `npm run typecheck`, `npm run build`
- [ ] If scope remains, note the follow-up parts in the PR body

---
*Auto-filed by cna-issuer on {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}*
"""

        if dry_run:
            filed.append({"title": gap["title"], "labels": labels, "dry_run": True})
            continue

        number = await client.create_issue(gap["title"], body, labels)
        filed.append({"number": number, "title": gap["title"], "labels": labels})

    return filed


@workflows.activity()
async def check_board_hygiene() -> list[str]:
    """Detect board hygiene issues: missing status labels and body-only deps."""
    from worker.cna.github import GitHubClient

    client = GitHubClient.from_env()
    issues: list[str] = []

    all_issues = await client.list_all_open_issues()

    for raw in all_issues:
        number = raw["number"]
        title = raw["title"]
        labels = raw["labels"]
        body = raw["body"]

        has_track = any(l.startswith("track/") for l in labels)
        has_status = any(l.startswith("status/") for l in labels)

        # Check 1: track label without status label
        if has_track and not has_status:
            issues.append(
                f"#{number} '{title}': has track/ label but no status/ label — unclaimable"
            )

        # Check 2: body depends-on without matching label
        body_deps = re.findall(r"depends-on:\s*#(\d+)", body)
        label_deps = {
            l.split("/")[1] for l in labels if l.startswith("depends/")
        }
        for dep in body_deps:
            if dep not in label_deps:
                issues.append(
                    f"#{number} '{title}': body depends-on: #{dep} "
                    f"but no depends/{dep} label — invisible on board"
                )

    return issues


@workflows.workflow.define(name="cna-issuer")
class CnaIssuerWorkflow:
    @workflows.workflow.entrypoint
    async def run(self, input: IssuerInput) -> IssuerOutput:
        hygiene_issues = await check_board_hygiene()
        data = await fetch_board_and_docs()
        gaps = await detect_gaps(data)

        notes = [
            f"dry_run={input.dry_run}",
            f"Detected {len(gaps)} gaps from progress docs",
        ]
        if hygiene_issues:
            notes.append(f"Board hygiene: {len(hygiene_issues)} issues found")
            for issue in hygiene_issues:
                notes.append(f"  hygiene: {issue}")

        if not gaps:
            return IssuerOutput(
                gaps_found=0,
                filed=[],
                hygiene_issues=hygiene_issues,
                notes=notes + ["No gaps detected — board covers all quantified work"],
            )

        filed = await file_gap_issues(gaps, input.dry_run)
        return IssuerOutput(
            gaps_found=len(gaps),
            filed=filed,
            hygiene_issues=hygiene_issues,
            notes=notes,
        )
