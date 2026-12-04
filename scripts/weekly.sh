#!/usr/bin/env bash
#
# The scheduled forecasting run, for cron on the cluster.
#
# Making a forecast needs the model, and the model needs a GPU, so this half of
# the pipeline has to run where Slurm is. It starts the vLLM server if it is
# not already up, forecasts every location for the current reference date,
# rebuilds the site, and pushes the result to GitHub. Scoring is somebody
# else's job: .github/workflows/refresh.yml re-ranks the archive every day
# from public data, with no GPU involved.
#
# Safe to run more than once in a week. A location already in the archive for
# this reference date is left alone, so a re-run after a partial failure
# finishes the job rather than overwriting a forecast that was made honestly
# before the week happened.
#
#   ./scripts/weekly.sh                 forecast, rebuild, commit, push
#   FLUFC_LOCATIONS="US CA NY" ./scripts/weekly.sh   (default: all 53)
#   FLUFC_WORKERS=4 ./scripts/weekly.sh   locations forecast at once (6)
#   FLUFC_PUSH=0 ./scripts/weekly.sh    do everything but publish to this repo
#   FLUFC_SUBMIT=0 ./scripts/weekly.sh  no PR to the CDC FluSight hub
#                                       (scripts/submit_flusight.sh)
#   FLUFC_EMAIL=you@example.com ./scripts/weekly.sh   mail the summary
#
# The mail only goes out for a week that forecast something or tried and
# failed; a re-run that finds every location already in the archive is silent.
#
# The forecast is for the coming Saturday and is made before the hub's
# deadline for it (Wednesday 23:00 ET), as a real submission would be. Run any
# later and the tools see data, news and other teams' forecasts that a real
# team would not have had, so a run past the deadline forecasts nothing.
#
# The GPU is the weak link. The group partitions can be full for the better
# part of a day, and a single 20-minute wait for one lost 2026-10-31 (the job
# finally started the next morning, after the deadline, and sat idle). So the
# job is queued at noon, `./scripts/weekly.sh queue`, and the 15:00 run keeps
# waiting for it until MARGIN minutes before the deadline. If the model is
# still not up by then, the week is skipped and the queued job cancelled, so
# nothing is left holding someone else's GPU.
#
# Install (Wednesdays: queue at 12:00 Pacific; forecast at 15:00, after NHSN's
# Wednesday release and before the 20:00 Pacific deadline):
#   crontab -e
#   0 12 * * 3 /accounts/grad/$USER/flu-forecasting-llm/scripts/weekly.sh queue
#   0 15 * * 3 /accounts/grad/$USER/flu-forecasting-llm/scripts/weekly.sh

set -uo pipefail

REPO=${FLUFC_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
LOCATIONS=${FLUFC_LOCATIONS:-all}   # "all": every FluSight location, US first
WORKERS=${FLUFC_WORKERS:-6}
PUSH=${FLUFC_PUSH:-1}
SUBMIT=${FLUFC_SUBMIT:-1}       # 0: do not send a PR to the FluSight hub
HUB_NEWS=0
STOP_MODEL=${FLUFC_STOP_MODEL:-1}
QWEN=${QWEN_BIN:-$HOME/.local/bin/qwen}
QWEN_SBATCH=${QWEN_SBATCH:-$HOME/LLM-qwen/serve_qwen.sbatch}
EMAIL=${FLUFC_EMAIL:-}
# Minutes before the deadline at which the run stops waiting for a GPU. One
# location takes 3-16 minutes once the model answers. No new location starts
# in the last 30 minutes, and the run is killed 10 minutes before the
# deadline, so the PR to the hub always goes out with what is finished.
MARGIN=${FLUFC_MARGIN_MIN:-40}

# cron hands us a nearly empty environment, and USER is not in it. The qwen
# helper indexes its Slurm job and its scratch log dir off USER under `set -u`,
# so an unset one killed the run before it forecast anything (2026-09-02).
# Exporting it here means the cron entry does not depend on a login shell
# having set it, whichever node the job lands on.
export USER="${USER:-$(id -un)}"

cd "$REPO" || { echo "no such directory: $REPO" >&2; exit 2; }
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"

# The coming Saturday (today, on a Saturday), whether its deadline has passed
# (1 if the run is still in time, 0 if not), and the epoch second at which to
# stop waiting for a GPU.
read -r REFERENCE_DATE IN_TIME CUTOFF STOP_AT HARD_STOP < <(MARGIN="$MARGIN" python3 - <<'EOF'
import datetime as dt, os
from zoneinfo import ZoneInfo
et = ZoneInfo("America/New_York")
now = dt.datetime.now(et)
saturday = now.date() + dt.timedelta(days=(5 - now.weekday()) % 7)
deadline = dt.datetime.combine(saturday - dt.timedelta(days=3),
                               dt.time(23, 0), et)
cutoff = deadline - dt.timedelta(minutes=int(os.environ["MARGIN"]))
stop_at = deadline - dt.timedelta(minutes=30)
hard_stop = deadline - dt.timedelta(minutes=10)
print(saturday.isoformat(), int(now < deadline), int(cutoff.timestamp()),
      int(stop_at.timestamp()), int(hard_stop.timestamp()))
EOF
)

# `weekly.sh queue`: put the server job in the Slurm queue and leave, so it
# has hours rather than minutes to find a node. Quiet, and no lock: it only
# submits when no job exists and a forecast for this week is still to make.
if [ "${1:-}" = queue ]; then
    [ "$IN_TIME" = 1 ] || exit 0
    todo=0
    if [ "$LOCATIONS" = all ]; then
        done_n=$(ls "forecasts/$REFERENCE_DATE" 2>/dev/null \
                 | grep -E '^[A-Z0-9]+\.json$' | wc -l)
        [ "$done_n" -ge 53 ] || todo=1
    else
        for loc in $LOCATIONS; do
            [ -f "forecasts/$REFERENCE_DATE/$loc.json" ] || todo=1
        done
    fi
    [ "$todo" = 1 ] || exit 0
    if [ -z "$(squeue -u "$USER" -h -n qwen-vllm 2>/dev/null)" ]; then
        sbatch "$QWEN_SBATCH"
    fi
    exit 0
fi

mkdir -p outputs/logs
STAMP=$(date +%Y%m%d-%H%M%S)
LOG="outputs/logs/weekly-$STAMP.log"
exec > >(tee -a "$LOG") 2>&1

say() { echo "[$(date +%H:%M:%S)] $*"; }

OUTCOME="did not finish"

# Mail goes out unless the run turns out to have been a no-op; see QUIET below.
# Starting at 0 means a crash, which never reaches that check, is still
# reported -- silence should mean "nothing happened", not "something broke".
QUIET=0

# What the run did, in the form of something worth opening. Cron's own MAILTO
# would send the whole log every week, which is a reliable way to teach the
# reader to ignore it; this sends the four lines that change.
finish() {
    local code=$?
    rm -rf "$LOCK"
    # Release the GPU however the run ended, so a crash or a missed deadline
    # does not leave the server job idling on another group's node.
    if [ "$STOP_MODEL" = "1" ] && [ -x "$QWEN" ]; then
        say "releasing the GPU"
        "$QWEN" down || true
    fi
    [ -n "$EMAIL" ] || return
    [ "$QUIET" = 0 ] || { say "nothing forecast this week; no mail"; return; }
    {
        echo "$OUTCOME"
        echo
        echo "host      $(hostname -s)"
        echo "reference ${REFERENCE_DATE:-?}"
        echo "exit      $code"
        echo "log       $REPO/$LOG"
        echo
        echo "https://github.com/chasehmathis/flu-forecasting-llm"
        echo
        echo "--- last 25 lines ---"
        tail -25 "$LOG" 2>/dev/null
    } | mail -s "flufc weekly: $OUTCOME" "$EMAIL" 2>/dev/null \
      && say "emailed $EMAIL" || say "could not send mail to $EMAIL"
}

# Only one run at a time, across every machine that shares this home
# directory. Cron is per-node here but $HOME is not, so the same entry can sit
# on more than one login node and fire twice at the same minute -- and the
# "already in the archive" check does not help when both runs start before
# either has written anything. mkdir is the one operation NFS makes atomic.
LOCK="$REPO/outputs/.weekly.lock"
if mkdir "$LOCK" 2>/dev/null; then
    echo "$(hostname -s) $$ $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$LOCK/owner"
    trap finish EXIT
else
    OWNER=$(cat "$LOCK/owner" 2>/dev/null || echo "unknown")
    # A run killed mid-flight would otherwise block every later one, so a lock
    # older than six hours is treated as wreckage rather than a live run.
    if [ -n "$(find "$LOCK" -maxdepth 0 -mmin +360 2>/dev/null)" ]; then
        say "breaking a stale lock held by $OWNER"
        rm -rf "$LOCK"
        mkdir "$LOCK" 2>/dev/null || { say "lost the race for the lock"; exit 0; }
        echo "$(hostname -s) $$ $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$LOCK/owner"
        trap finish EXIT
    else
        say "another run holds the lock ($OWNER); nothing to do"
        exit 0
    fi
fi

say "weekly run in $REPO, locations: $LOCATIONS"

if [ "$IN_TIME" != "1" ]; then
    say "past the deadline for $REFERENCE_DATE (Wednesday 23:00 ET); a forecast now would see data from after it, so nothing is forecast"
    OUTCOME="missed the deadline for $REFERENCE_DATE"
    exit 6
fi
say "reference date $REFERENCE_DATE, before its deadline"

# Start from whatever is on the remote: the daily rescore writes to docs/ too,
# and rebasing first is cheaper than resolving a conflict after the fact.
if [ "$PUSH" = "1" ] && git remote get-url origin >/dev/null 2>&1; then
    git pull --rebase --autostash || say "warning: pull failed, continuing"
fi

# `qwen up` starts the Slurm job if it is not already running and blocks until
# the API answers, which takes about four minutes from cold -- but it gives up
# after 20 minutes in the queue. A pending job stays queued when it does, so
# calling it again keeps the job's place; this does that until the cutoff.
# Returns 1 if the model is still not up at the cutoff.
model_up() {
    [ -x "$QWEN" ] || { say "no qwen helper at $QWEN; assuming a server is already reachable"; return 0; }
    say "bringing the model up (waiting until $(date -d "@$CUTOFF" +%H:%M) at most)"
    while :; do
        # Checked before each try: `timeout 0` would mean no limit at all.
        LEFT=$(( CUTOFF - $(date +%s) ))
        [ "$LEFT" -gt 0 ] || return 1
        timeout "$LEFT" "$QWEN" up && return 0
        say "model not up yet; still waiting"
        sleep 60
    done
}

# The group partitions preempt: the owners took the GPU back 6 minutes into a
# test run (2026-12-03), and every location still to go failed. So a run with
# failures brings the model up again and goes on with the locations not yet in
# the archive, up to three tries, while new locations may still start. If the
# GPU never comes, the hub step below still sends whatever is finished.
STATUS=3
for attempt in 1 2 3; do
    if ! model_up; then
        say "no GPU before the cutoff for $REFERENCE_DATE"
        [ "$attempt" = 1 ] && OUTCOME="no GPU before the deadline for $REFERENCE_DATE"
        break
    fi
    say "forecasting, try $attempt ($WORKERS at a time; no new location after" \
        "$(date -d "@$STOP_AT" +%H:%M), killed at $(date -d "@$HARD_STOP" +%H:%M))"
    # Each finished location is archived as it lands, so a run that is killed
    # still leaves everything it finished for the hub step below.
    LEFT=$(( HARD_STOP - $(date +%s) ))
    if [ "$LEFT" -le 0 ]; then
        say "too close to the deadline to forecast"
        STATUS=7
        break
    fi
    timeout -k 30 "$LEFT" python3 -m flufc.cli weekly --locations $LOCATIONS \
        --reference-date "$REFERENCE_DATE" --workers "$WORKERS" \
        --stop-at "$STOP_AT"
    STATUS=$?
    if [ "$STATUS" = 124 ] || [ "$STATUS" = 137 ]; then
        say "forecasting cut off at $(date +%H:%M) to leave time for the hub"
        break
    fi
    [ "$STATUS" = 0 ] && break
    [ "$(date +%s)" -lt "$STOP_AT" ] || break
    say "some locations failed (exit $STATUS); trying them again"
done
say "flufc weekly exited $STATUS"
SUMMARY=$(grep -E "^made [0-9]" "$LOG" | tail -1)
if [ -n "$SUMMARY" ]; then
    OUTCOME="$SUMMARY (exit $STATUS)"
elif [ "$OUTCOME" = "did not finish" ]; then
    OUTCOME="no summary (exit $STATUS)"
fi

# Submit to the CDC FluSight hub as a pull request, before the publishing
# steps below, any of which can end the run. Re-running is harmless: an open
# PR is updated and a week the hub already has is skipped.
if [ "$SUBMIT" = "1" ]; then
    say "submitting $REFERENCE_DATE to the FluSight hub"
    HUB_RESULT=$("$REPO/scripts/submit_flusight.sh" "$REFERENCE_DATE" 2>&1 | tail -1)
    say "$HUB_RESULT"
    OUTCOME="$OUTCOME; $HUB_RESULT"
    # Anything but "already in the hub" is worth a mail: a new PR, or a failure.
    case "$HUB_RESULT" in
        *"already in the hub"*) ;;
        *) HUB_NEWS=1 ;;
    esac
fi

# A re-run in a week whose locations are already in the archive forecasts
# nothing and has nothing to say, so it says nothing: mail is for a week that
# produced a forecast, or tried to and failed. An unreadable summary counts as
# a failure and is mailed, on the theory that a run which cannot report what it
# did is itself the news.
if [ "$STATUS" = 0 ] && [ "$HUB_NEWS" = 0 ] \
   && [ "$(awk '{print $2}' <<<"$SUMMARY")" = "0" ] \
   && [ "$(awk '{print $6}' <<<"$SUMMARY")" = "0" ]; then
    QUIET=1
    say "made nothing (every location was already in the archive)"
fi

# Publish whatever was produced, even if one location failed: a partial week is
# still a week, and the missing location is visible on the page by its absence.
if [ "$PUSH" != "1" ]; then
    say "FLUFC_PUSH=0, leaving the working tree alone"
    exit $STATUS
fi

git add forecasts docs 2>/dev/null
if git diff --cached --quiet; then
    say "nothing new to publish"
    OUTCOME="$OUTCOME, nothing new to publish"
    exit $STATUS
fi

NEW=$(git diff --cached --name-only -- forecasts \
      | grep -E 'forecasts/[0-9-]+/[A-Z0-9]+\.json$' \
      | sed -E 's|forecasts/([0-9-]+)/([A-Z0-9]+)\.json|\1 \2|' | tr '\n' ',' \
      | sed 's/,$//')
N_NEW=$(tr ',' '\n' <<<"$NEW" | grep -c .)
[ "$N_NEW" -gt 4 ] && NEW="${REFERENCE_DATE} ($N_NEW locations)"
git commit -q -m "forecasts: ${NEW:-site rebuild}" \
           -m "Made by scripts/weekly.sh on $(hostname -s) at $STAMP." \
    || { say "commit failed"; exit 4; }

BRANCH=$(git rev-parse --abbrev-ref HEAD)
say "pushing $BRANCH"
git push origin "$BRANCH" || { say "push failed -- commit is local"; exit 5; }
OUTCOME="$OUTCOME, published"
say "published: https://github.com/chasehmathis/flu-forecasting-llm"
exit $STATUS
