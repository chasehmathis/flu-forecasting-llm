#!/usr/bin/env bash
#
# Submit one week's forecast to the CDC FluSight hub as a pull request.
#
#   ./scripts/submit_flusight.sh 2026-12-12
#
# Needs a sparse clone of the hub at $FLUFC_HUB (default ~/FluSight-forecast-hub)
# with origin = cdcepi/FluSight-forecast-hub and fork = your fork, which is
# how it was set up on SCF:
#
#   git clone --filter=blob:none --sparse https://github.com/cdcepi/FluSight-forecast-hub.git
#   cd FluSight-forecast-hub
#   git sparse-checkout set hub-config model-metadata model-output/UCB_Stat-LLMagent
#   git remote add fork git@github.com:chasehmathis/FluSight-forecast-hub.git
#
# Each week gets its own branch off the hub's main, with the forecast file and,
# until the hub has it, the model metadata. The branch is pushed to the fork and
# a PR opened with `gh`. Safe to re-run: an open PR is updated in place, and a
# week the hub already holds is left alone. Without a logged-in `gh` the branch
# is still pushed and the line to open the PR by hand is printed.
#
# The last line of output is a one-line outcome, for weekly.sh's summary mail.

set -uo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
HUB=${FLUFC_HUB:-$HOME/FluSight-forecast-hub}
MODEL_ID=${FLUFC_MODEL_ID:-UCB_Stat-LLMagent}
UPSTREAM=cdcepi/FluSight-forecast-hub
FORK_OWNER=${FLUFC_FORK_OWNER:-chasehmathis}
REF=${1:?usage: submit_flusight.sh YYYY-MM-DD}
BRANCH="$MODEL_ID-$REF"

fail() { echo "hub: $*"; exit 1; }

[ -d "$HUB/.git" ] || fail "no hub clone at $HUB"
cd "$HUB" || fail "cannot enter $HUB"

git fetch -q origin main || fail "could not fetch the hub"
# Start clean from the hub's main: a leftover file from an earlier export would
# otherwise block the checkout or slip into this week's commit.
git clean -fdq -- "model-output/$MODEL_ID" "model-metadata/$MODEL_ID.yml"
git checkout -q -f -B "$BRANCH" origin/main || fail "could not branch off main"

# FLUFC_EXPORT_LATE=1 lets a past week through, to test the pipeline; the hub
# rejects late forecasts, so never set it for a real submission.
python3 "$REPO/scripts/export_flusight.py" --hub "$HUB" \
    --reference-date "$REF" --model-id "$MODEL_ID" \
    --no-hints ${FLUFC_EXPORT_LATE:+--late} \
    || fail "export failed for $REF, nothing submitted"

git add "model-output/$MODEL_ID" "model-metadata/$MODEL_ID.yml"
if git diff --cached --quiet; then
    git checkout -q main 2>/dev/null
    echo "hub: $REF is already in the hub, nothing to submit"
    exit 0
fi
git commit -q -m "$MODEL_ID $REF" || fail "commit failed"
OUT=$(git push -q -f fork "$BRANCH" 2>&1) || fail "push to the fork failed: $OUT"
git checkout -q main

if ! gh auth status >/dev/null 2>&1; then
    echo "hub: pushed $BRANCH but gh is not logged in; open the PR at" \
         "https://github.com/$UPSTREAM/compare/main...$FORK_OWNER:$BRANCH"
    exit 1
fi

PR=$(gh pr list --repo "$UPSTREAM" --head "$BRANCH" --state open \
        --json url --jq '.[0].url // empty' 2>/dev/null)
if [ -n "$PR" ]; then
    echo "hub: updated $PR"
    exit 0
fi
PR=$(gh pr create --repo "$UPSTREAM" --base main --head "$FORK_OWNER:$BRANCH" \
        --title "$MODEL_ID forecast $REF" \
        --body "Weekly US \`wk inc flu hosp\` quantile forecast from $MODEL_ID for reference date $REF, made by an automated pipeline before the deadline." \
        2>&1 | tail -1)
case "$PR" in
    https://*) echo "hub: opened $PR" ;;
    *) fail "could not open the PR: $PR" ;;
esac
