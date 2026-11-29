#!/usr/bin/env python3
"""Per-item contamination matches for one corpus (input to follow-up 5's re-score).

``aggregate_by_domain.py`` reduces a corpus's per-domain hit files to rates and
distinct-item counts. This script reads the same hit files with the same gates
(one DONE sentinel per domain or shard, canary passed, every injected spike
recovered and then removed, a hits file behind every sentinel) and writes one
row per evaluation item instead of the totals, so the re-score can drop the
matched items. It refuses to write anything unless its distinct-item counts
equal the committed results file's ``totals`` (distinct_items_stem, _gold, _any).

Output (csv.gz), one row per item of eval_items.jsonl.gz, in file order:
  row,label,doc_id,stem_assessable,gold_assessable,stem_matched,gold_matched,domains
``domains`` lists the corpus domains whose documents matched the item
(semicolon-separated, empty when unmatched). Assessable follows the audit's
8-word floor (aggregate_by_domain.MIN_WIDTH); an unassessable field is never
counted as clean, and ``*_matched`` is only ever set on assessable fields
because the index holds no unassessable fields.

Usage:
  python item_matches.py --hits DIR --items eval_items.jsonl.gz \\
      --domains chat,code,general,math,science \\
      --expected results_refhq-new-v1.json --out matches_refhq-new-v1.csv.gz
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

from aggregate_by_domain import FIELD_GOLD, FIELD_STEM, MIN_WIDTH


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--hits", required=True, type=Path)
    p.add_argument("--items", required=True, type=Path)
    p.add_argument("--domains", required=True, help="comma-separated")
    p.add_argument("--expected", required=True, type=Path, help="committed results_<corpus>.json")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()

    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    expected = json.loads(args.expected.read_text(encoding="utf-8"))
    if sorted(expected["domains"]) != sorted(domains):
        raise SystemExit(f"--domains {domains} differ from the results file's {sorted(expected['domains'])}")

    items = []
    with gzip.open(args.items, "rt", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            items.append((rec["label"], rec["doc_id"], int(rec["stem_words"]) >= MIN_WIDTH,
                          int(rec["gold_words"]) >= MIN_WIDTH))
    if len(items) != expected["n_items"]:
        raise SystemExit(f"{len(items)} items, results file has {expected['n_items']}")

    matched = {FIELD_STEM: set(), FIELD_GOLD: set()}
    item_domains: dict[int, set[str]] = defaultdict(set)
    spikes = spikes_expected = 0
    for domain in domains:
        sentinels = sorted(args.hits.glob(f"DONE_{domain}.json")) + sorted(args.hits.glob(f"DONE_{domain}__*.json"))
        if not sentinels:
            raise SystemExit(f"missing DONE sentinel for {domain}")
        for sentinel in sentinels:
            one = json.loads(sentinel.read_text(encoding="utf-8"))
            if not one.get("canary_ok"):
                raise SystemExit(f"{sentinel.name}: canary did not pass")
            if one["spikes_recovered"] != one["spikes_injected"]:
                raise SystemExit(f"{sentinel.name}: positive controls not fully recovered")
            spikes_expected += one["spikes_injected"]
            hits = args.hits / f"hits_{sentinel.name[len('DONE_'):-len('.json')]}.jsonl.gz"
            if not hits.exists():
                raise SystemExit(f"{hits.name}: sentinel present but hits file missing")
            with gzip.open(hits, "rt", encoding="utf-8") as fh:
                for line in fh:
                    rec = json.loads(line)
                    if rec["domain"] == "__spike__":
                        spikes += 1
                        continue
                    for item_row, field in rec["items"]:
                        matched[int(field)].add(int(item_row))
                        item_domains[int(item_row)].add(domain)
    if spikes != spikes_expected:
        raise SystemExit(f"removed {spikes} spike rows, expected {spikes_expected}")

    got = {"distinct_items_stem": len(matched[FIELD_STEM]), "distinct_items_gold": len(matched[FIELD_GOLD]),
           "distinct_items_any": len(matched[FIELD_STEM] | matched[FIELD_GOLD])}
    want = {k: expected["totals"][k] for k in got}
    print(f"{expected['corpus']}: got {got}, committed {want}")
    if got != want:
        raise SystemExit("per-item counts do not reproduce the committed totals; nothing written")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["row", "label", "doc_id", "stem_assessable", "gold_assessable", "stem_matched", "gold_matched",
                    "domains"])
        for row, (label, doc_id, stem_ok, gold_ok) in enumerate(items):
            w.writerow([row, label, doc_id, int(stem_ok), int(gold_ok), int(row in matched[FIELD_STEM]),
                        int(row in matched[FIELD_GOLD]), ";".join(sorted(item_domains.get(row, ())))])
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
