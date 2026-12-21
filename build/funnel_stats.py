#!/usr/bin/env python3
"""Refresh funnel-stats.json: public 7-day / 30-day aggregates of the key funnel events.

Reads the Workers Analytics Engine dataset through the Cloudflare SQL API and
writes a small static JSON file at the repository root (served by GitHub Pages
at https://quantenergy.tech/funnel-stats.json). Run daily by
.github/workflows/funnel-stats.yml; the file is only rewritten when a count
changed, so the workflow makes no commit on a quiet day.

    python3 build/funnel_stats.py

Environment:
    CF_ACCOUNT_ID        Cloudflare account id                (repository secret)
    CF_ANALYTICS_TOKEN   API token, Account Analytics Read     (repository secret)
    CF_AE_DATASET        Analytics Engine dataset (default ecocompute_funnel)
    FUNNEL_STATS_OUT     output path (default <repo>/funnel-stats.json)
    FUNNEL_STATS_API     API base URL (override for local tests only)

Only counts are published: the four key events are never sampled, so each
number is the real count of first-party /v1/track beacons for that event in
the window. No IP address, user agent or per-visitor row ever leaves
Cloudflare through this script. Without the two secrets it exits 0 without
touching the file, so the scheduled workflow stays green before setup.
"""
import json
import os
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT = os.path.join(ROOT, "funnel-stats.json")
DEFAULT_API = "https://api.cloudflare.com/client/v4"
DEFAULT_DATASET = "ecocompute_funnel"
KEY_EVENTS = ("open_estimator", "click_colab", "click_github", "copy_run_cmd")
WINDOWS = (("7d", 7), ("30d", 30))
SCHEMA = "ecocompute-funnel-stats/1"
NOTES = ("Counts of first-party /v1/track funnel beacons per key event (key events are never "
         "sampled, so each count is the real number of beacons) over the trailing 7 and 30 days. "
         "Aggregated counts only - no IP addresses, no user agents, no per-visitor rows. "
         "Refreshed daily by .github/workflows/funnel-stats.yml; Analytics Engine retention is 90 days.")


def sql_for(dataset, days):
    events = ", ".join("'%s'" % e for e in KEY_EVENTS)
    return ("SELECT index1 AS event, SUM(_sample_interval) AS n FROM %s "
            "WHERE _timestamp > NOW() - INTERVAL '%d' DAY AND index1 IN (%s) "
            "GROUP BY event" % (dataset, days, events))


def query_counts(api_base, account_id, token, dataset, days):
    url = "%s/accounts/%s/analytics_engine/sql" % (api_base.rstrip("/"), account_id)
    req = urllib.request.Request(
        url,
        data=sql_for(dataset, days).encode("utf-8"),
        headers={
            "Authorization": "Bearer " + token,
            "Content-Type": "text/plain; charset=utf-8",
            "User-Agent": "ecocompute-funnel-stats/1 (+https://quantenergy.tech)",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:300]
        raise RuntimeError("Cloudflare SQL API returned HTTP %d: %s" % (exc.code, detail))
    except urllib.error.URLError as exc:
        raise RuntimeError("Cloudflare SQL API unreachable: %s" % (exc.reason,))
    try:
        payload = json.loads(body)
    except ValueError:
        raise RuntimeError("Cloudflare SQL API returned non-JSON: %s" % body[:200])
    rows = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise RuntimeError("Cloudflare SQL API response has no data rows: %s" % body[:200])
    counts = dict.fromkeys(KEY_EVENTS, 0)
    for row in rows:
        if isinstance(row, dict) and row.get("event") in counts:
            counts[row["event"]] = int(float(row.get("n") or 0))
    return counts


def build_doc(counts, dataset, stamp):
    return {
        "schema": SCHEMA,
        "dataset": dataset,
        "updated_at": stamp,
        "window_days": {name: days for name, days in WINDOWS},
        "events": list(KEY_EVENTS),
        "windows": counts,
        "notes": NOTES,
    }


def unchanged(existing, doc):
    if not isinstance(existing, dict) or existing.get("updated_at") is None:
        return False
    return (existing.get("schema") == doc["schema"]
            and existing.get("dataset") == doc["dataset"]
            and existing.get("events") == doc["events"]
            and existing.get("windows") == doc["windows"])


def main():
    account_id = os.environ.get("CF_ACCOUNT_ID", "").strip()
    token = os.environ.get("CF_ANALYTICS_TOKEN", "").strip()
    if not account_id or not token:
        print("funnel-stats: CF_ACCOUNT_ID / CF_ANALYTICS_TOKEN not set - skipping (nothing written)")
        return 0
    dataset = os.environ.get("CF_AE_DATASET", DEFAULT_DATASET).strip() or DEFAULT_DATASET
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", dataset):
        print("funnel-stats: invalid CF_AE_DATASET %r" % dataset, file=sys.stderr)
        return 1
    api_base = os.environ.get("FUNNEL_STATS_API", DEFAULT_API)
    out = os.environ.get("FUNNEL_STATS_OUT", DEFAULT_OUT)
    try:
        counts = {name: query_counts(api_base, account_id, token, dataset, days)
                  for name, days in WINDOWS}
    except RuntimeError as exc:
        print("funnel-stats: %s" % exc, file=sys.stderr)
        return 1
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    doc = build_doc(counts, dataset, stamp)
    existing = None
    if os.path.exists(out):
        try:
            with open(out, "rb") as fh:
                existing = json.loads(fh.read().decode("utf-8"))
        except ValueError:
            existing = None
    if unchanged(existing, doc):
        print("funnel-stats: unchanged (7d=%s, 30d=%s)" % (counts["7d"], counts["30d"]))
        return 0
    with open(out, "wb") as fh:
        fh.write((json.dumps(doc, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    print("funnel-stats: wrote %s (7d=%s, 30d=%s)" % (out, counts["7d"], counts["30d"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
