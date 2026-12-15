#!/usr/bin/env python3
"""Build labels.csv + summary.md + review.csv from a label predictions.jsonl.

Usage:
  anime-library-index summarize predictions.jsonl --out-dir out/
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

CHAR_MAIN = 0.85
REVIEW_MARGIN = 0.15


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="anime-library-index summarize")
    ap.add_argument("predictions", type=Path, help="predictions.jsonl from the label command")
    ap.add_argument("--out-dir", type=Path, default=Path("."), help="output directory")
    args = ap.parse_args(argv)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(l) for l in args.predictions.read_text(encoding="utf-8").splitlines() if l.strip()]
    errors = [r for r in rows if "error" in r]
    rows = [r for r in rows if "error" not in r]

    with (out_dir / "labels.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["rel_path", "rating", "rating_general", "rating_sensitive",
                    "rating_questionable", "rating_explicit", "rating_margin",
                    "characters_main(>=0.85)", "characters_all(>=0.05)", "general_top_tags"])
        for r in sorted(rows, key=lambda x: x["rel_path"]):
            chars = r.get("characters", {})
            main_chars = ";".join(f"{k}({v})" for k, v in sorted(chars.items(), key=lambda kv: -kv[1]) if v >= CHAR_MAIN)
            all_chars = ";".join(f"{k}({v})" for k, v in sorted(chars.items(), key=lambda kv: -kv[1]))
            gen = ";".join(t for t, s in r.get("general_top", [])[:15])
            rs = r["rating_scores"]
            w.writerow([r["rel_path"], r["rating"], rs.get("general"), rs.get("sensitive"),
                        rs.get("questionable"), rs.get("explicit"), r["rating_margin"],
                        main_chars, all_chars, gen])

    char_counter = Counter()
    for r in rows:
        for k, v in r.get("characters", {}).items():
            if v >= CHAR_MAIN:
                char_counter[k] += 1
    n_main = sum(1 for r in rows if any(v >= CHAR_MAIN for v in r.get("characters", {}).values()))
    n_half = sum(1 for r in rows if any(v >= 0.5 for v in r.get("characters", {}).values()))
    n_none = sum(1 for r in rows if not r.get("characters"))
    review = sorted((r for r in rows if r["rating_margin"] < REVIEW_MARGIN),
                    key=lambda x: x["rating_margin"])

    with (out_dir / "review.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["rel_path", "rating_argmax", "margin", "scores"])
        for r in review:
            w.writerow([r["rel_path"], r["rating"], r["rating_margin"],
                        json.dumps(r["rating_scores"], ensure_ascii=False)])

    n = len(rows)
    pct = (lambda x: f"{x / n:.1%}" if n else "-")
    lines = [f"# Labeling summary ({n} images, {len(errors)} errors)", "",
             "## Rating distribution (argmax)",
             f"- {dict(Counter(r['rating'] for r in rows))}", "",
             f"## Character coverage (main threshold {CHAR_MAIN})",
             f"- character >= {CHAR_MAIN}: {n_main} ({pct(n_main)})",
             f"- character >= 0.50: {n_half} ({pct(n_half)})",
             f"- no character >= 0.05: {n_none} ({pct(n_none)})", "",
             f"## Most frequent characters (>= {CHAR_MAIN})",
             *[f"- {c}: {cnt}" for c, cnt in char_counter.most_common(20)], "",
             f"## Needs review: rating margin < {REVIEW_MARGIN}: "
             f"{len(review)} ({pct(len(review))}), see review.csv"]
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
