#!/usr/bin/env bash
# Create all labels required by the cna-orchestrator workflow.
# Usage: bash scripts/setup-labels.sh [owner/repo]
set -euo pipefail

REPO="${1:-maximilianhenning/cna-simulator}"

create_label() {
  local name="$1" color="$2" description="$3"
  gh label create "$name" --repo "$REPO" --color "$color" --description "$description" 2>/dev/null \
    || gh label edit "$name" --repo "$REPO" --color "$color" --description "$description" 2>/dev/null \
    || echo "  (label '$name' already exists)"
}

echo "Setting up labels on $REPO..."

create_label "track/map" "1d76db" "Map terrain and grid work"
create_label "track/map-section-a" "0e8a16" "Map section A terrain data"
create_label "track/map-section-b" "0e8a16" "Map section B terrain data"
create_label "track/map-section-c" "0e8a16" "Map section C terrain data"
create_label "track/map-section-d" "0e8a16" "Map section D terrain data"
create_label "track/map-section-e" "0e8a16" "Map section E terrain data"
create_label "track/data" "8c3a9a" "Canonical data transcription"
create_label "track/mechanics" "5319e7" "Rules engine and mechanics work"
create_label "status/ready" "3d323e" "Eligible for claiming"
create_label "status/in-flight" "c1f3c1" "Claimed by a run"
create_label "status/blocked" "8c3ffe" "Cannot proceed without resolution"
create_label "needs-human" "2499f8" "Requires the user's decision"
create_label "priority/high" "d73a4a" "High priority"
create_label "priority/normal" "6bdda7" "Normal priority"
create_label "priority/low" "6bdda7" "Low priority"
create_label "auto-decomposed" "fbca04" "Auto-filed by cna-decompose workflow"

echo "Done. depends/<n> labels are created dynamically as issues are filed."
