# Operations and disaster recovery

Complete guide for operating, recovering, and recreating the cna-orchestrator
deployment. Everything needed to rebuild the system from scratch is documented
here — no session context required.

## Architecture overview

```
GitHub (cna-simulator)          Mistral Studio              GitHub (cna-simulator)
┌──────────────────┐           ┌──────────────────┐        ┌──────────────────┐
│ Issue board      │──fetch───▶│ cna-orchestrator │──PRs──▶│ Pull requests    │
│ (labels, deps)   │           │ (every 30 min)   │        │ CI checks        │
│                  │◀──labels──│                  │◀─merge─│                  │
│ Progress docs    │──read────▶│ cna-decompose    │──issues─▶│ New issues       │
│                  │           │ (daily 06:00)    │        │                  │
│                  │◀──digest──│ cna-digest       │        │                  │
│                  │  (6h)     │ (every 6 hours)  │        │                  │
└──────────────────┘           └──────────────────┘        └──────────────────┘
```

## Prerequisites

### 1. Mistral workspace

- Mistral organization with pay-as-you-go enabled
- Workspace secrets created (see below)
- Deployer roles: Workflows access; `cloud_user` for worker sandboxes

### 2. GitHub fine-grained PAT

Create at https://github.com/settings/personal-access-tokens/new:

- **Name:** `cna-orchestrator`
- **Repository access:** Only select repositories → `maximilianhenning/cna-simulator`
- **Permissions:**
  - Contents: Read and write
  - Issues: Read and write
  - Pull requests: Read and write
  - Actions: Read

Store the token as a Mistral workspace secret named `cna_github_token`.

### 3. Mistral API key

Create a Mistral API key in the workspace settings. Store it as a workspace
secret named `mistral_api_key`.

### 4. GitHub labels

Run the label setup script (requires `gh` CLI authenticated):

```sh
bash scripts/setup-labels.sh
```

Or create manually:

| Label | Color | Description |
|-------|-------|-------------|
| `track/map` | `#1d76db` | Map terrain and grid work |
| `track/map-section-a` | `#0e8a16` | Map section A terrain data |
| `track/map-section-b` | `#0e8a16` | Map section B terrain data |
| `track/map-section-c` | `#0e8a16` | Map section C terrain data |
| `track/map-section-d` | `#0e8a16` | Map section D terrain data |
| `track/map-section-e` | `#0e8a16` | Map section E terrain data |
| `track/data` | `#8c3a9a` | Canonical data transcription |
| `track/mechanics` | `#5319e7` | Rules engine and mechanics |
| `status/ready` | `#3d323e` | Eligible for claiming |
| `status/in-flight` | `#c1f3c1` | Claimed by a run |
| `status/blocked` | `#8c3ffe` | Cannot proceed |
| `needs-human` | `#2499f8` | Requires user decision |
| `priority/high` | `#d73a4a` | High priority |
| `priority/normal` | `#6bdda7` | Normal priority |
| `priority/low` | `#6bdda7` | Low priority |
| `auto-decomposed` | `#fbca04` | Auto-filed by cna-decompose |

`depends/<n>` labels are created dynamically as issues are filed.

## Deployment

### Deploy the workflow

```sh
# From the orchestrator repo root
mistral apps deploy
```

Or via the Mistral MCP tools:

```
deploy_workflow_deployment(
  deployment_name="cna-orchestrator-worker",
  github_url="https://github.com/maximilianhenning/cna-simulator-orchestrator",
  revision="main",
  build_directory=".",
  dockerfile_path="deploy/docker/Dockerfile.worker",
  hardened=true,
  secrets=[
    {secret_name: "cna_github_token", env_var_name: "CNA_GITHUB_TOKEN"},
    {secret_name: "mistral_api_key", env_var_name: "MISTRAL_CLIENT_API_KEY"},
  ],
)
```

### Create schedules

```python
# cna-orchestrator: every 30 minutes, real runs, 2 parallel workers
create_workflow_schedule(
    workflow_identifier="cna-orchestrator",
    deployment_name="cna-orchestrator-worker",
    schedule={
        "input": {"dry_run": False, "max_workers": 2, "max_wait_minutes": 60},
        "intervals": [{"every": "PT30M"}],
        "policy": {"overlap": 1, "pause_on_failure": False},
    },
)

# cna-digest: every 6 hours
create_workflow_schedule(
    workflow_identifier="cna-digest",
    deployment_name="cna-orchestrator-worker",
    schedule={
        "input": {},
        "intervals": [{"every": "PT6H"}],
        "policy": {"overlap": 1, "pause_on_failure": False},
    },
)

# cna-decompose: daily at 06:00 UTC, dry-run first
create_workflow_schedule(
    workflow_identifier="cna-decompose",
    deployment_name="cna-orchestrator-worker",
    schedule={
        "input": {"dry_run": True},
        "cron_expressions": ["0 6 * * *"],
        "policy": {"overlap": 1, "pause_on_failure": False},
    },
)
```

After confirming the decompose dry-run produces sensible output, update its
schedule to `{"dry_run": False}` to enable automatic issue filing.

## Monitoring

### Studio URL

https://console.mistral.ai/build/workflows/deployments/cna-orchestrator-worker

### Check recent executions

```python
list_executions(workflow_identifier="cna-orchestrator", limit=10)
```

### Check schedule status

```python
list_workflow_schedules()
```

### Board digest

The `cna-digest` workflow posts a summary to a GitHub issue titled
"Orchestrator board digest" every 6 hours. Check that issue for status
without querying GitHub directly.

## Disaster recovery

### Scenario: Mistral Studio deployment deleted

1. Recreate workspace secrets (`cna_github_token`, `mistral_api_key`)
2. Redeploy: `mistral apps deploy` from the orchestrator repo
3. Recreate all three schedules (see "Create schedules" above)
4. Verify with a manual dry-run: `{"dry_run": true, "max_workers": 1}`

### Scenario: GitHub PAT expired or revoked

1. Create a new fine-grained PAT (see "Prerequisites" above)
2. Update the `cna_github_token` workspace secret in Mistral Studio
3. Redeploy the deployment to pick up the new secret
4. No code changes needed

### Scenario: GitHub labels deleted

Run `bash scripts/setup-labels.sh` or recreate manually (see table above).
Existing issues retain their label associations if labels are deleted and
recreated with the same name.

### Scenario: Orchestrator repo force-pushed or corrupted

The orchestrator repo is the source of truth for all workflow code. If it's
corrupted, restore from a clone or fork. The simulator repo (`cna-simulator`)
contains no orchestrator code — only the task board, docs, and ownership map.

### Scenario: Full rebuild from zero

1. Clone both repos
2. Create Mistral workspace secrets
3. Create GitHub PAT and store as secret
4. Run `bash scripts/setup-labels.sh` on the simulator repo
5. Deploy the orchestrator
6. Create all three schedules
7. Seed the issue board (issues are the task queue — if starting fresh,
   file initial issues from the progress docs)
8. Run a manual dry-run to verify
9. Enable the schedules

## Routine maintenance

### Updating worker prompts

Edit `apps/worker/src/worker/cna/prompts.py`, run tests, commit, push.
Redeploy: `mistral apps deploy` or via MCP `deploy_workflow_deployment`.

### Adjusting schedules

Use `create_workflow_schedule` with the existing `schedule_id` to update.
List schedules first to get the ID:

```python
list_workflow_schedules(workflow_name="cna-orchestrator")
```

### Adjusting worker concurrency

Update the `cna-orchestrator` schedule input: `{"max_workers": N}`.
Higher values increase parallelism but also cost and failure blast radius.

### Pausing the system

```python
pause_workflow_schedule(schedule_id="...")
```

Or pause all schedules from the Studio UI.
