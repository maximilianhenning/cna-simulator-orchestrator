import re

from .models import Task

STANDING_RULES = """You are a worker on the CNA simulator project: a headless TypeScript/Node
simulator for the original SPI 1979 board game The Campaign for North Africa.
The repository is seeded at ./repo on the main branch with node_modules already
installed — do NOT run npm ci or npm install unless node_modules is missing or
commands fail with 'module not found' (then run `npm ci` once). Work only inside ./repo.

Before editing anything, read docs/AUTOMATION.md and the sections of
docs/progress.md and docs/rules-coverage.md relevant to your task's track and
rule area (grep for your case/chart number rather than loading whole files).
Skim docs/source-issues.md for rulings matching your task's keywords. Loading
all four files in full wastes context and session time. For issues containing a
cna-scope-id marker, read that package in docs/scope-baseline.md and its structured
entry in docs/scope-baseline.json before editing.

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
- **CI MUST pass before you finish. This is a hard requirement, not a suggestion.**
  node_modules is pre-installed and dependencies are unchanged, so do NOT reinstall.
  To verify, run exactly these two commands and confirm zero failures:
  1. `npm test 2>&1 | tail -5` — this builds (tsc) and runs the full suite; confirm `# fail 0`
  2. `npm run typecheck 2>&1 | tail -5` — confirm zero errors
  (`npm test` already runs `npm run build`, so a separate build step is redundant.)
  If either fails, fix and re-run. **Time-box fixing: after 2 failed fix attempts,
  stop and commit your best working state.** Document the remaining failures in
  the PR body. A partial, documented PR is far better than looping until the
  session times out and produces nothing — a timeout wastes the entire session.
- When adding data records (terrain, charts, counters, OA rows), check for and
  update any tests that assert specific counts, totals, or set sizes. Search the
  test directory for the module you edited and update every count assertion to
  match your changes before running the full suite — a red suite means rejection.
- Stage files by explicit path. Never git add -A. Never commit .cache/, dist/,
  node_modules/ or coverage output.
- Update docs/rules-coverage.md with case-level entries (source + PDF page, module,
  rule IDs, test links) for every rule area you touch.
- For cna-scope-id tasks, update the structured source data and docs/scope-overrides.json
  rather than inventing detail in prose. Regenerate docs/scope-baseline.json and
  docs/scope-baseline.md with npm run scope:build, then run npm run scope:validate.
  Completion, retirement, and replacement claims require objective evidence in the
  structured baseline; never hand-edit the generated report.
- Append a progress entry to your track's log file:
  - track/map* → `docs/automation/progress-log-map.md`
  - track/data → `docs/automation/progress-log-data.md`
  - track/mechanics → `docs/automation/progress-log-mechanics.md`
  Do NOT edit `docs/automation/progress-log.md` (coordinator-only) or other tracks' logs.
- Stay inside your track's file ownership (below). Do not edit files owned by other
  tracks; record needed changes as a note in your PR body instead.
- Do not push anywhere and do not merge anything. Leave your changes in the working
  tree of ./repo: modified and untracked files are collected by the orchestrator,
  which publishes them on a branch and opens the pull request for you.
- **Time budget: your session is capped at 110 minutes total, including setup.**
  Aim to have a committable, test-passing state well before the cap. Roughly:
  first 15 min reading sources and planning, next 60 min doing the work, final
  20 min running tests and writing the PR summary. If you approach the cap without
  a passing suite, commit your best working state and document what remains —
  an incomplete PR with notes beats a timeout that produces nothing, because a
  timeout discards the whole session.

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
   - The seed hook pre-renders your map section page + TERRAIN KEY into `.cache/sources/`.
   - Map section pages: page 188 (A) through 192 (E). TERRAIN KEY is on page 188 (Map A).
   - If a needed page is not in `.cache/sources/`, render it from the S1 PDF:
     `mkdir -p /tmp/sources && curl -sL -o /tmp/sources/s1.pdf https://www.spigames.net/PDFv2/CampaignNorthAfrica.pdf`
     then `pdftoppm -png -r 150 -f <page> -l <page> /tmp/sources/s1.pdf /tmp/sources/page-<page>`
     and copy to `.cache/sources/`. (Page images are not committed to the repo.)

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
   - Update count assertions in `test/map-terrain/section-<x>.test.ts` to match your changes.

5. **Quality bar**:
   - Every record must be visually verified — do not add classifier-auto-accept records.
   - If a hex is ambiguous after multiple reads, skip it and note it in docs/progress.md rather than guessing.
   - Aim for 15-20 verified hexes per session. Quality over quantity. Smaller batches prevent timeouts.
"""


DATA_WORKFLOW = """
## Data transcription workflow (binding for track/data tasks)

You are transcribing chart/table data from source PDFs into TypeScript data files.

1. **Source setup**: Pre-rendered chart pages (S1 PDF 96-111) are in `.cache/sources/`.
   For pages outside this range, render them: `pdftoppm -png -r 150 -f <page> -l <page> /tmp/sources/s1.pdf /tmp/sources/page-<page>`
   (Download S1 first if not already present: `mkdir -p /tmp/sources && curl -sL -o /tmp/sources/s1.pdf https://www.spigames.net/PDFv2/CampaignNorthAfrica.pdf`)

2. **Reading charts**:
   - Render at 150 DPI minimum — chart text is dense and lower resolutions lose detail.
   - Cross-reference duplicate printings when available (S1 vs S6.x splits).
   - Record values EXACTLY as printed, including footnote markers (**, †, etc.).
   - If a value is ambiguous, preserve both readings in notes rather than guessing.

3. **Recording**:
   - Add records to the appropriate file in `src/scenario/` or `src/scenario/charts/`.
   - Include source attribution: PDF page, chart/case identifier.
   - Update count assertions in the matching test file.
   - Run `npm test` — count-assertion tests will fail if you add records without updating them.

4. **Quality bar**: Transcribe the bounded scope from the issue — one chart or ~10 rows,
   not the complete chart. If the issue names a row range, stay inside it. If more work
   remains, note the remaining rows in the PR body for a follow-up issue. Partial, correct
   transcription inside the scope cap beats an incomplete attempt at the whole chart.
"""

MECHANICS_WORKFLOW = """
## Mechanics implementation workflow (binding for track/mechanics tasks)

You are implementing game rules from the CNA rulebook into the TypeScript engine.

1. **Rule reading strategy**:
   - Read the specific rule cases cited in the issue body from S1 PDF.
   - Download and render the relevant pages at 150 DPI:
     `mkdir -p /tmp/sources && curl -sL -o /tmp/sources/s1.pdf https://www.spigames.net/PDFv2/CampaignNorthAfrica.pdf`
     then `pdftoppm -png -r 150 -f <page> -l <page> /tmp/sources/s1.pdf /tmp/sources/page-<page>`
   - Read the official examples attached to each case — they are binding test vectors.
   - Check `docs/source-issues.md` for existing SI rulings that affect your task.

2. **Implementation approach**:
   - Start by writing tests that encode the official examples as golden test vectors.
   - Then implement the minimum code to make those tests pass.
   - Use the existing patterns in `src/engine/cna/` — study `cp-economy.ts`,
     `breaking-off.ts`, and `continual-movement.ts` for reference.
   - Every mechanic needs a rule ID (e.g., `cna.8.24`) linking code to source.

3. **Test requirements**:
   - Positive tests: official examples and normal cases.
   - Negative tests: invalid inputs, illegal actions.
   - Boundary tests: exact threshold values.
   - Update existing test files when modifying existing modules — the pre-merge
     review checks that changed source files have corresponding test changes.
   - For a new leaf module, use the exact same basename for its test file (for
     example, `formation-assignment.ts` → `formation-assignment.test.ts`); do not
     rely on a differently named suite to satisfy pre-merge review.

4. **Time management**:
   - The worker window is 110 minutes TOTAL, including ~10 min sandbox setup.
     Budget ~20 min for rule reading, ~45 min for implementation, ~25 min for
     tests and validation. Hard stop at ~95 min elapsed.
   - Implement the smallest complete increment: one sub-mechanic with its tests.
     If the case has multiple parts (costs, endpoints, state changes, integration),
     do one part and document the rest in the PR body.
   - If you cannot finish, commit what works and document the remaining work
     in the PR body. Partial progress with clear handoff notes is valuable.

5. **Pre-merge review awareness**:
   - If you modify `src/engine/cna/*.ts`, you MUST also modify the corresponding
     test file (e.g., `test/cna-module.test.ts`, `test/mechanics/breaking-off.test.ts`).
   - Creating a new test file is fine, but existing test files for modified
     modules must also be updated.
"""


RESUME_WORKFLOW = """
## Resuming previous work (this is a continuation)

A previous worker session already worked on this task. The repository you are
seeded with already contains their changes (you are on the PR branch, not main).

Previous attempt changed these files:
{previous_files}

Previous PR body:
{previous_body}

**Your job**: Continue from where the previous worker left off. Do NOT redo
completed work. Read the existing changes, understand what was done, and:
1. Verify the previous work is correct (run tests, check for issues)
2. Complete any remaining work from the acceptance criteria
3. Fix any problems you find in the previous work
4. If the previous work is complete and correct, say so and finish — do not
   make unnecessary changes just to appear busy.

**Checkpoint discipline**: Commit your work in logically complete units as you
go. If your session times out, the next worker will resume from your commits.
Never leave the repository in a broken intermediate state.
"""


def build_worker_prompt(
    task: Task,
    ownership_doc: str,
    previous_work: dict | None = None,
) -> str:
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
    elif task.track.startswith("data"):
        prompt += DATA_WORKFLOW
    elif task.track.startswith("mechanics"):
        prompt += MECHANICS_WORKFLOW

    if previous_work is not None:
        resume_section = RESUME_WORKFLOW.format(
            previous_files="\n".join(f"- {f}" for f in previous_work.get("files", [])),
            previous_body=previous_work.get("body", "(no body)")[:2000],
        )
        prompt += resume_section

    return prompt


def branch_name(task: Task) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", task.title.lower()).strip("-")[:40].strip("-")
    return f"cna/{task.number}-{slug or 'task'}"
