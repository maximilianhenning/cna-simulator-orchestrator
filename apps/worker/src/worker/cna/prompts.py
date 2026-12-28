import re

from .models import Task

STANDING_RULES = """You are a worker on the CNA simulator project: a headless TypeScript/Node
simulator for the original SPI 1979 board game The Campaign for North Africa.
The repository is seeded at ./repo on the main branch. Work only inside ./repo.

Before editing anything, read docs/progress.md, docs/rules-coverage.md,
docs/AUTOMATION.md and docs/source-issues.md.

Binding project rules:
- Never invent rules, values, or data. Transcribe only from the registered sources,
  with the source case/chart identifier and PDF page recorded for every entry.
- OCR output is untrusted until checked against the page image.
- Never read a PDF directly or transfer binary files through shell/base64 output.
  Fetch only the registered source needed, render only required pages with
  pdftoppm at 150 DPI or lower, and crop dense rows before reading an image.
- Keep tool output bounded: redirect noisy commands to /tmp logs and read only
  their tails. Do not load full PDFs, image sets, node_modules, or cache trees
  into the session.
- All existing rulings (SI-001 and later) in docs/source-issues.md are binding.
  New ambiguities: open an issue labeled needs-human with the evidence; do not
  decide them yourself. Never present project decisions as official errata.
- No reduced scenarios, placeholder mechanics, or invented shortcuts. Never present
  synthetic or partial runs as a valid campaign or balance evidence.
- Stack: TypeScript on Node.js >= 22, zero runtime dependencies, node:test.
  Do not add dependencies without justification.
- npm test, npm run typecheck and npm run build must pass before you finish.
- When adding data records (terrain, charts, counters, OA rows), check for and
  update any tests that assert specific counts, totals, or set sizes. Tests like
  "base terrain counts match pilot + classifier-auto-accept sets" or "verification
  method breakdown" have hardcoded expectations that break when you add records.
  Search the test directory for the module you edited and update every count
  assertion to match your changes. Run npm test and fix every failure before
  finishing — a red test suite means your PR will be rejected by CI.
- Stage files by explicit path. Never git add -A. Never commit .cache/, dist/,
  node_modules/ or coverage output.
- Update docs/rules-coverage.md with case-level entries (source + PDF page, module,
  rule IDs, test links) for every rule area you touch, and update the progress log
  named in docs/AUTOMATION.md for your track.
- Stay inside your track's file ownership (below). Do not edit files owned by other
  tracks; record needed changes as a note in your PR body instead.
- Do not push anywhere and do not merge anything. Leave your changes in the working
  tree of ./repo: modified and untracked files are collected by the orchestrator,
  which publishes them on a branch and opens the pull request for you.

Task:
#{number} {title}
Track: {track}
Priority: {priority}

{body}

File ownership for all tracks:
{ownership_doc}
"""


MAP_WORKFLOW = """
## Map verification workflow (binding for track/map-* tasks)

You are doing visual map terrain verification. Follow this proven workflow:

1. **Source setup** (do this FIRST, before any verification):
   - Download S6.10 from https://www.spigames.net/spigames.net/rules_downloads.htm
   - Render the map section PDF and TERRAIN KEY (PDF 1) at 150 DPI: `pdftoppm -png -r 150 -f <page> -l <page> input.pdf output`
   - The TERRAIN KEY on PDF 1 is your ground truth for all terrain class decisions.

2. **Generate classifier candidates**:
   - Run `python3 scripts/hash-hex-tiles.py --section <X> --classify-all` to get ranked predictions.
   - Prioritize: rare classes (rough, salt-marsh, coast) > low-confidence predictions > bulk clear/sea.
   - Do NOT spend time verifying high-confidence clear/sea predictions — those are already auto-accepted.

3. **Visual verification method**:
   - Crop ±160px around each candidate hex at 3× upscale for contextual reads.
   - Compare directly against the printed TERRAIN KEY symbols.
   - Contact sheets alone are unreliable — edge contamination from neighboring hexes causes false positives. Always resolve with high-zoom contextual crops.
   - If a classifier prediction conflicts with visual evidence, trust the visual evidence and note the correction.

4. **Recording**:
   - Add records to `src/scenario/map-terrain/section-<x>.ts` using the `verified()` helper.
   - Include: hexId, base terrain, verification: 'visual-tile', verifiedAt date, source, and notes describing the visual evidence.
   - Update count assertions in `test/map-terrain.test.ts` to match your changes.

5. **Quality bar**:
   - Every record must be visually verified — do not add classifier-auto-accept records.
   - If a hex is ambiguous after multiple reads, skip it and note it in docs/progress.md rather than guessing.
   - Aim for 30-50 verified hexes per session. Quality over quantity.
"""


def build_worker_prompt(task: Task, ownership_doc: str) -> str:
    prompt = STANDING_RULES.format(
        number=task.number,
        title=task.title,
        track=task.track,
        priority=task.priority,
        body=task.body,
        ownership_doc=ownership_doc,
    )
    if task.track.startswith("map"):
        prompt += MAP_WORKFLOW
    return prompt


def branch_name(task: Task) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", task.title.lower()).strip("-")[:40].strip("-")
    return f"cna/{task.number}-{slug or 'task'}"
