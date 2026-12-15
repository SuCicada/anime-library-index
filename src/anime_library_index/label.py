#!/usr/bin/env python3
"""
Production labeling with WD EVA02-Large Tagger v3 (ONNX, GPU if available).

Read-only on the source library: never moves / renames / deletes images.
Writes predictions.jsonl incrementally (flush per image) and is resumable:
rerunning skips rel_paths already present in the output file.

Per image it stores:
  rel_path, rating_scores (4), rating (argmax), rating_margin (top1-top2),
  characters {tag: score >= 0.05}, general_top [[tag, score]...] (top 40, >= 0.35),
  seconds.  Errors are recorded per-file and do not stop the run.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path


RATINGS = ["general", "sensitive", "questionable", "explicit"]
EXTS = {".jpg", ".jpeg", ".png", ".jfif", ".webp"}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="anime-library-index label")
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="output predictions.jsonl")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args(argv)

    import numpy as np
    import onnxruntime as ort
    from PIL import Image

    from huggingface_hub import hf_hub_download
    repo = "SmilingWolf/wd-eva02-large-tagger-v3"
    onnx_file = hf_hub_download(repo, "model.onnx")
    csv_file = hf_hub_download(repo, "selected_tags.csv")
    tags: list[tuple[str, int]] = []
    with open(csv_file, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            tags.append((row["name"], int(row["category"])))

    providers = ["CPUExecutionProvider"]
    if args.device in ("auto", "cuda") and "CUDAExecutionProvider" in ort.get_available_providers():
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    sess = ort.InferenceSession(onnx_file, providers=providers)
    print("providers in use:", sess.get_providers(), flush=True)
    input_name = sess.get_inputs()[0].name
    size = sess.get_inputs()[0].shape[2] or 448

    done: set[str] = set()
    if args.out.exists():
        for line in args.out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["rel_path"])
    paths = sorted(p for p in args.root.rglob("*") if p.suffix.lower() in EXTS)
    print(f"total images: {len(paths)}, already done: {len(done)}", flush=True)

    def preprocess(p: Path) -> np.ndarray:
        im = Image.open(p).convert("RGB")
        side = max(im.size)
        canvas = Image.new("RGB", (side, side), (255, 255, 255))
        canvas.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
        canvas = canvas.resize((size, size), Image.LANCZOS)
        return np.asarray(canvas, dtype=np.float32)[None, :, :, ::-1]

    n_ok = n_err = 0
    t_start = time.time()
    with args.out.open("a", encoding="utf-8") as out:
        for i, p in enumerate(paths, 1):
            rel = str(p.relative_to(args.root))
            if rel in done:
                continue
            t0 = time.time()
            try:
                probs = sess.run(None, {input_name: preprocess(p)})[0][0]
                rating, chars, general = {}, {}, []
                for (name, cat), score in zip(tags, probs):
                    s = float(score)
                    if cat == 9 and name in RATINGS:
                        rating[name] = s
                    elif cat == 4 and s >= 0.05:
                        chars[name] = round(s, 4)
                    elif cat == 0 and s >= 0.35:
                        general.append((name, round(s, 4)))
                general.sort(key=lambda kv: -kv[1])
                ranked = sorted(rating.items(), key=lambda kv: -kv[1])
                row = {"rel_path": rel, "rating_scores": {k: round(v, 4) for k, v in rating.items()},
                       "rating": ranked[0][0], "rating_margin": round(ranked[0][1] - ranked[1][1], 4),
                       "characters": chars, "general_top": general[:40],
                       "seconds": round(time.time() - t0, 3)}
                n_ok += 1
            except Exception as e:  # corrupt file etc: record and continue
                row = {"rel_path": rel, "error": f"{type(e).__name__}: {e}"}
                n_err += 1
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            if i % 50 == 0 or i == len(paths):
                print(f"{i}/{len(paths)} ok={n_ok} err={n_err} elapsed={time.time()-t_start:.0f}s", flush=True)
    print(f"DONE ok={n_ok} err={n_err} total_elapsed={time.time()-t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
