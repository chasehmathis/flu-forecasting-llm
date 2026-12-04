#!/usr/bin/env python3
"""Copy this week's forecast into a FluSight hub clone, ready for a pull request.

The archive already writes the hub's columns, one CSV per location
(forecasts/<reference_date>/<LOC>.csv). The hub wants one file per week for
all locations together, at

    model-output/<team>-<model>/<reference_date>-<team>-<model>.csv

and checks it against hub-config/tasks.json when the PR opens. This script
combines the location files, runs the same checks locally first (task ids,
target_end_date, the 23 quantile levels, monotone and non-negative values),
writes the file into your clone of the hub, and copies the model metadata in
beside it. It does not commit, push or open the PR; it prints those commands.

    python3 scripts/export_flusight.py --hub ~/FluSight-forecast-hub
    python3 scripts/export_flusight.py --hub ... --reference-date 2026-12-05
    python3 scripts/export_flusight.py --hub ... --dry-run     check only

The hub takes a week's forecast only before Wednesday 23:00 ET ahead of its
reference date (a Saturday), so a past week is refused unless --late is given,
which is for testing the checks, not for submitting.
"""

import argparse
import csv
import datetime as dt
import filecmp
import json
import math
import shutil
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

REPO = Path(__file__).resolve().parent.parent
MODEL_ID = "UCB_Stat-LLMagent"
COLUMNS = ["reference_date", "target", "horizon", "target_end_date",
           "location", "output_type", "output_type_id", "value"]
# The hub requires whole numbers for admission counts (model-output/README).
# Rounding each quantile half-up keeps them in order.
INTEGER_TARGETS = {"wk inc flu hosp", "peak inc flu hosp"}
ET = ZoneInfo("America/New_York")


class ExportError(Exception):
    pass


def coming_saturday(now):
    """The reference date a forecast made at `now` is for (today on a Saturday)."""
    return now.date() + dt.timedelta(days=(5 - now.weekday()) % 7)


def deadline(reference_date):
    """Wednesday 23:00 ET before the reference date."""
    return dt.datetime.combine(reference_date - dt.timedelta(days=3),
                               dt.time(23, 0), ET)


def allowed(task_id):
    """Every value a task id may take, required or optional."""
    return set((task_id.get("required") or []) + (task_id.get("optional") or []))


def load_round(tasks_path, reference_date):
    """{target: [model_task, ...]} for the round that holds this reference date."""
    config = json.loads(tasks_path.read_text())
    for rnd in config["rounds"]:
        tasks = {}
        for task in rnd["model_tasks"]:
            if reference_date not in allowed(task["task_ids"]["reference_date"]):
                continue
            for target in allowed(task["task_ids"]["target"]):
                tasks.setdefault(target, []).append(task)
        if tasks:
            return tasks
    raise ExportError(f"no round in {tasks_path} accepts reference_date "
                      f"{reference_date}")


def read_rows(paths, reference_date):
    rows = []
    for path in paths:
        with path.open(newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames != COLUMNS:
                raise ExportError(f"{path}: columns {reader.fieldnames}, "
                                  f"expected {COLUMNS}")
            rows.extend(reader)
    if not rows:
        raise ExportError("no forecast rows to export")
    bad = {r["reference_date"] for r in rows} - {reference_date}
    if bad:
        raise ExportError(f"rows for other reference dates: {sorted(bad)}")
    return rows


def check(rows, tasks, reference_date):
    """Raise ExportError listing every way the rows break the hub's rules."""
    errors = []
    ref = dt.date.fromisoformat(reference_date)
    groups = {}
    seen = set()
    for i, r in enumerate(rows, start=2):
        where = f"row {i} ({r['location']} {r['target']} h={r['horizon']})"
        key = tuple(r[c] for c in COLUMNS[:-1])
        if key in seen:
            errors.append(f"{where}: duplicate row")
        seen.add(key)

        candidates = tasks.get(r["target"])
        if not candidates:
            errors.append(f"{where}: target not accepted this round")
            continue
        task = next((t for t in candidates
                     if r["output_type"] in t["output_type"]), None)
        if task is None:
            errors.append(f"{where}: output_type {r['output_type']!r} not "
                          f"accepted for this target")
            continue
        ids = task["task_ids"]
        try:
            horizon = int(r["horizon"])
        except ValueError:
            errors.append(f"{where}: horizon is not an integer")
            continue
        if horizon not in allowed(ids["horizon"]):
            errors.append(f"{where}: horizon not accepted")
        if r["location"] not in allowed(ids["location"]):
            errors.append(f"{where}: location not accepted")
        if r["target_end_date"] != (ref + dt.timedelta(weeks=horizon)).isoformat():
            errors.append(f"{where}: target_end_date should be "
                          f"{ref + dt.timedelta(weeks=horizon)}")

        spec = task["output_type"][r["output_type"]]
        try:
            value = float(r["value"])
        except ValueError:
            errors.append(f"{where}: value {r['value']!r} is not a number")
            continue
        lo, hi = spec["value"].get("minimum"), spec["value"].get("maximum")
        if (lo is not None and value < lo) or (hi is not None and value > hi):
            errors.append(f"{where}: value {value} outside [{lo}, {hi}]")
        if r["output_type"] == "quantile":
            groups.setdefault((r["location"], r["target"], horizon),
                              (spec, []))[1].append(r)

    for (loc, target, horizon), (spec, group) in sorted(groups.items()):
        where = f"{loc} {target} h={horizon}"
        # The hub reads output_type_id as text, so 0.5 must be written "0.5".
        wanted = {str(float(q)) for q in spec["output_type_id"]["required"]}
        have = {r["output_type_id"] for r in group}
        if have != wanted:
            missing = sorted(wanted - have, key=float)
            extra = sorted(have - wanted)
            errors.append(f"{where}: quantile levels wrong (missing {missing}, "
                          f"unexpected {extra})")
            continue
        values = [float(r["value"]) for r in
                  sorted(group, key=lambda r: float(r["output_type_id"]))]
        if any(b < a for a, b in zip(values, values[1:])):
            errors.append(f"{where}: quantiles decrease somewhere")

    if errors:
        raise ExportError("forecast fails the hub checks:\n  "
                          + "\n  ".join(errors))
    return groups


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--hub", required=True, type=Path,
                   help="local clone of (your fork of) FluSight-forecast-hub")
    p.add_argument("--reference-date",
                   help="Saturday, YYYY-MM-DD (default: the coming Saturday)")
    p.add_argument("--locations", nargs="+",
                   help="location codes (default: every CSV for the week)")
    p.add_argument("--model-id", default=MODEL_ID)
    p.add_argument("--late", action="store_true",
                   help="allow a week whose deadline has passed (testing only)")
    p.add_argument("--dry-run", action="store_true",
                   help="run the checks, write nothing")
    p.add_argument("--no-hints", action="store_true",
                   help="do not print the git/gh steps (submit_flusight.sh does them)")
    args = p.parse_args(argv)

    try:
        now = dt.datetime.now(ET)
        ref = (dt.date.fromisoformat(args.reference_date)
               if args.reference_date else coming_saturday(now))
        if ref.weekday() != 5:
            raise ExportError(f"reference date {ref} is not a Saturday")
        due = deadline(ref)
        if now >= due and not args.late:
            raise ExportError(f"the deadline for {ref} was "
                              f"{due:%a %Y-%m-%d %H:%M %Z}; the hub will not "
                              f"take it now")
        if now.date() < ref - dt.timedelta(days=6) and not args.late:
            raise ExportError(f"the hub opens {ref} for submission on "
                              f"{ref - dt.timedelta(days=6)}, not yet")

        tasks_path = args.hub / "hub-config" / "tasks.json"
        if not tasks_path.is_file():
            raise ExportError(f"{tasks_path} not found; is --hub a clone of "
                              f"FluSight-forecast-hub?")
        week = REPO / "forecasts" / ref.isoformat()
        # The archive writes a location's .json after its .csv, so a .csv
        # without one is a run that was cut off and is left out.
        paths = ([week / f"{loc}.csv" for loc in args.locations]
                 if args.locations else
                 sorted(c for c in week.glob("*.csv")
                        if c.with_suffix(".json").is_file()))
        missing = [str(x) for x in paths if not x.is_file()]
        if missing or not paths:
            raise ExportError(f"no forecast for {ref}: "
                              f"{', '.join(missing) or week}")

        # The hub rejects a file in which any location is wrong, so a
        # location that fails the checks is dropped, and the rest still go.
        tasks = load_round(tasks_path, ref.isoformat())
        rows, dropped = [], []
        for path in paths:
            try:
                part = read_rows([path], ref.isoformat())
                check(part, tasks, ref.isoformat())
                rows.extend(part)
            except ExportError as e:
                dropped.append(path.stem)
                print(f"warning: leaving out {path.stem}: {e}",
                      file=sys.stderr)
        if not rows:
            raise ExportError(f"no location for {ref} passes the hub checks")
        groups = check(rows, tasks, ref.isoformat())
        locations = sorted({r["location"] for r in rows},
                           key=lambda c: (c != "US", c))
        print(f"{ref}: {len(rows)} rows, {len(groups)} quantile tasks, "
              f"{len(locations)} locations -- passes the hub checks"
              + (f"; left out {' '.join(dropped)}" if dropped else ""))

        out = (args.hub / "model-output" / args.model_id
               / f"{ref}-{args.model_id}.csv")
        meta_src = REPO / "hub" / "model-metadata" / f"{args.model_id}.yml"
        meta_dst = args.hub / "model-metadata" / meta_src.name
        if not meta_src.is_file():
            raise ExportError(f"{meta_src} not found")
        if args.dry_run:
            print(f"dry run: would write {out}")
            return 0

        for r in rows:
            if r["target"] in INTEGER_TARGETS:
                r["value"] = str(math.floor(float(r["value"]) + 0.5))
        order = {c: i for i, c in enumerate(locations)}
        rows.sort(key=lambda r: (order[r["location"]], r["target"],
                                 int(r["horizon"]), r["output_type"],
                                 float(r["output_type_id"])))
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=COLUMNS,
                                    lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {out}")

        if not meta_dst.is_file() or not filecmp.cmp(meta_src, meta_dst,
                                                     shallow=False):
            meta_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(meta_src, meta_dst)
            print(f"copied metadata to {meta_dst} (include it in the PR)")
    except ExportError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    if args.no_hints:
        return 0
    branch = f"{args.model_id}-{ref}"
    print(f"""
next, in {args.hub} (upstream = cdcepi/FluSight-forecast-hub, origin = your fork):
  git checkout main && git pull upstream main
  git checkout -b {branch}
  git add model-output/{args.model_id} model-metadata/{meta_src.name}
  git commit -m "{args.model_id} {ref}"
  git push -u origin {branch}
  gh pr create --repo cdcepi/FluSight-forecast-hub --fill
PR must be open, with checks passing, by {due:%a %Y-%m-%d %H:%M %Z}.""")
    return 0


if __name__ == "__main__":
    sys.exit(main())
