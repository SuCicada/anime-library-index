#!/usr/bin/env python3
"""Embed the full WD v3 tag vocabulary (general + character) with a multilingual
embedding model (fastembed / multilingual-e5-large), so natural-language queries
in any language can be translated into Danbooru tags.

Outputs (in --out dir): tags.json (list of {tag, category}), tag_vectors.npy (L2-normalized).
"""
import argparse
import csv
import json
from pathlib import Path



def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="anime-library-index build-tagvec")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="intfloat/multilingual-e5-large")
    args = ap.parse_args(argv)

    import numpy as np
    args.out.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import hf_hub_download
    csv_file = hf_hub_download("SmilingWolf/wd-eva02-large-tagger-v3", "selected_tags.csv")
    tags = []
    with open(csv_file, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cat = int(row["category"])
            if cat in (0, 4):  # general + character only
                tags.append({"tag": row["name"], "category": cat})
    print(f"vocabulary: {len(tags)} tags", flush=True)

    from fastembed import TextEmbedding
    try:
        model = TextEmbedding(model_name=args.model, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    except Exception as e:
        print("CUDA provider failed, CPU fallback:", e, flush=True)
        model = TextEmbedding(model_name=args.model)
    texts = [t["tag"].replace("_", " ") for t in tags]
    vecs = np.array(list(model.embed(texts, batch_size=256)), dtype=np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
    np.save(args.out / "tag_vectors.npy", vecs)
    (args.out / "tags.json").write_text(json.dumps(tags, ensure_ascii=False), encoding="utf-8")
    print(f"saved {vecs.shape} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
