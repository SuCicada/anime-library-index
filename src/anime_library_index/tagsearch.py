#!/usr/bin/env python3
"""Layer-1 semantic search prototype: natural-language query -> nearest Danbooru
tags (vector match over the WD vocabulary) -> exact tag lookup in the labeled
library index (predictions.jsonl from label.py).

Usage:
  anime-library-index search "beach swimsuit" --predictions predictions.jsonl
  (queries may be in any language; the embedding model is multilingual)

Prints JSON: {query, matched_tags: [{tag, sim, images}], images: [{rel_path, rating, score, matched}]}.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


_cache: dict = {}


def _model():
    if "model" not in _cache:
        from fastembed import TextEmbedding
        try:
            _cache["model"] = TextEmbedding(model_name="intfloat/multilingual-e5-large",
                                            providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        except Exception:
            _cache["model"] = TextEmbedding(model_name="intfloat/multilingual-e5-large")
    return _cache["model"]


def search(query: str, tag_dir: Path, predictions: Path, top_tags: int = 12,
           top_images: int = 8, min_sim: float = 0.70) -> dict:
    import numpy as np
    tags = json.loads((tag_dir / "tags.json").read_text(encoding="utf-8"))
    vecs = np.load(tag_dir / "tag_vectors.npy")
    model = _model()
    q = np.array(list(model.query_embed([query]))[0], dtype=np.float32)
    q /= np.linalg.norm(q) + 1e-9
    sims = vecs @ q
    order = np.argsort(-sims)[:top_tags]
    matched = [(tags[i]["tag"], float(sims[i])) for i in order if sims[i] >= min_sim]

    # tag -> images index from the labeled library
    tag2imgs: dict[str, dict[str, float]] = {}
    meta: dict[str, dict] = {}
    for line in predictions.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if "error" in r:
            continue
        meta[r["rel_path"]] = {"rating": r["rating"], "characters": r.get("characters", {})}
        for t, s in r.get("general_top", []):
            tag2imgs.setdefault(t, {})[r["rel_path"]] = s
        for t, s in r.get("characters", {}).items():
            if s >= 0.85:
                tag2imgs.setdefault(t, {})[r["rel_path"]] = s

    scores: dict[str, float] = {}
    hits: dict[str, list] = {}
    for tag, sim in matched:
        for rel, ts in tag2imgs.get(tag, {}).items():
            scores[rel] = scores.get(rel, 0.0) + sim * ts
            hits.setdefault(rel, []).append(tag)
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])[:top_images]
    return {
        "query": query,
        "matched_tags": [{"tag": t, "sim": round(s, 3), "images": len(tag2imgs.get(t, {}))} for t, s in matched],
        "images": [{"rel_path": rel, "rating": meta[rel]["rating"], "score": round(sc, 3),
                    "matched": hits[rel]} for rel, sc in ranked],
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="anime-library-index search")
    ap.add_argument("query")
    ap.add_argument("--tag-dir", type=Path, default=Path("tagvec"),
                    help="directory written by build-tagvec (default: ./tagvec)")
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--top-tags", type=int, default=12)
    ap.add_argument("--top-images", type=int, default=8)
    ap.add_argument("--min-sim", type=float, default=0.70)
    a = ap.parse_args(argv)
    print(json.dumps(search(a.query, a.tag_dir, a.predictions, a.top_tags, a.top_images, a.min_sim),
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
