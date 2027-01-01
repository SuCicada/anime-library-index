# anime-library-index

Batch-tag a whole local anime image library — not one image at a time —
and search it by meaning. Built for people with thousands of saved
illustrations who want to actually find them again.

Everything runs locally. Your images are opened read-only: nothing is
moved, renamed, or deleted.

## What it does

- **`label`** — runs [WD EVA02-Large Tagger v3](https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3)
  (ONNX, GPU if available) over every image under a directory and writes
  `predictions.jsonl` incrementally, one line per image. It is
  **resumable**: rerunning skips images already in the output file, so a
  crashed or interrupted run over a big library just continues. Each
  record stores the four rating scores (general / sensitive /
  questionable / explicit), the winning rating and its margin, character
  tags with scores, and the top general tags. Corrupt files are recorded
  as errors and do not stop the run.
- **`summarize`** — turns `predictions.jsonl` into `labels.csv` (one row
  per image), `summary.md` (rating distribution, character coverage,
  most frequent characters), and `review.csv` (images whose rating
  margin is small enough to deserve a human look).
- **`build-tagvec`** — one-time step that embeds the tagger's full tag
  vocabulary with a multilingual embedding model.
- **`search`** — natural-language search in any language: your query is
  matched semantically against the Danbooru tag vocabulary, then resolved
  to exact tag lookups in your labeled library. "Beach swimsuit" and
  「海边的泳装」 both find `swimsuit` + `beach` images.

This pipeline is in real use on a personal library; the first production
run labeled an 804-image collection end to end, and the resumable design
comes from running it over much larger folders where a single pass takes
long enough that interruptions are a fact of life.

## Install

```sh
git clone https://github.com/SuCicada/anime-library-index
cd anime-library-index
pip install -e .            # labeling + summarize
pip install -e ".[search]"  # + semantic search
```

For GPU labeling, install `onnxruntime-gpu` in place of `onnxruntime`
(note: some packages pull in the CPU build as a dependency — if CUDA
disappears after installing the search extra, reinstall
`onnxruntime-gpu` afterwards and check the providers line the `label`
command prints at startup).

## Usage

```sh
# 1. Tag a library (resumable; safe to Ctrl-C and rerun)
anime-library-index label --root ~/Pictures/anime --out predictions.jsonl

# 2. Summarize
anime-library-index summarize predictions.jsonl --out-dir out/

# 3. One-time: build tag vectors for semantic search
anime-library-index build-tagvec --out tagvec/

# 4. Search by meaning, in any language
anime-library-index search "海边的泳装" --predictions predictions.jsonl
```

`search` prints JSON: the matched tags with similarity scores and image
counts, and the top images with their rating and which tags matched.

## Reading `predictions.jsonl`

`label` appends one UTF-8 JSON object per line. Check for an `error` key
before reading scores. Here are two invented records, one of each kind:

```jsonl
{"rel_path":"demo/kite.png","rating_scores":{"general":0.54,"sensitive":0.44,"questionable":0.02,"explicit":0.0},"rating":"general","rating_margin":0.1,"characters":{"kite_keeper":0.85,"wind_scout":0.6},"general_top":[["paper_kite",0.91],["wind",0.35]],"seconds":0.042}
{"rel_path":"demo/torn.png","error":"ValueError: invalid image data"}
```

| Field on success | JSON type | Meaning |
| --- | --- | --- |
| `rel_path` | string | Image path relative to `--root`. |
| `rating_scores` | object | Numeric scores for `general`, `sensitive`, `questionable` and `explicit`. |
| `rating` | string | Name of the highest-scoring rating. |
| `rating_margin` | number | Highest rating score minus the runner-up, calculated before rounding. |
| `characters` | object | Character tag names mapped to numeric scores. |
| `general_top` | array | Pairs of `[tag string, score number]`, highest score first. |
| `seconds` | number | Time spent processing this image, in seconds. |

On failure, the record contains only `rel_path` (string) and `error`
(string with the exception type and message). `summarize` counts errors
separately and `search` skips them.

### Why a saved tag might be missing from search

- [label.py](src/anime_library_index/label.py) stores character scores ≥ 0.05
  and up to 40 general tags scoring ≥ 0.35. It applies these cutoffs before
  rounding scores to four decimal places.
- [summarize.py](src/anime_library_index/summarize.py) counts a character as
  main at ≥ 0.85 (`CHAR_MAIN`). It flags rating margins < 0.15
  (`REVIEW_MARGIN`) for review. The kite example qualifies with a margin of 0.1.
- [tagsearch.py](src/anime_library_index/tagsearch.py) indexes all stored
  general tags but only character scores ≥ 0.85. In the example, you can
  look up `kite_keeper` as a character. The file also contains `wind_scout`,
  but its score of 0.6 falls below the lookup threshold.

## How long will 10,000 images take?

For a rough estimate, a [TagGUI comparison using the same WD model](https://github.com/jhc13/taggui/pull/297)
reported about 1.8 seconds per image on CPU and 0.2 seconds with DirectML.
At those rates 10,000 images would take **5 hours** and **33 minutes**,
respectively. The report doesn't specify the GPU model. This CLI uses CUDA,
so check your own mid-range GPU before planning a full run.

Run `label` on 100 representative images with `--device cpu`, then with
`--device cuda`. Use a fresh `--out` file for each run and check that
`providers in use` includes `CUDAExecutionProvider` for the second one.
Multiply the final `total_elapsed` by 100 to estimate seconds for 10,000
images. This excludes model download and startup.

The [ONNX file](https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3/tree/main)
is about 1.26 GB. Allow extra RAM for decoding and square padding. A
4,000-pixel long edge means at least 48 MB for the padded RGB canvas alone.
CUDA also needs VRAM for model weights and inference buffers. The tagger
processes one image at a time, but the path list and existing results
still take RAM.

To resume after Ctrl-C, reuse the same `--root` and `--out`. Each result
is flushed immediately. Every recorded relative path is skipped, including
errors, so retry a repaired image with a fresh output file.

## Model license

The tagging model, `SmilingWolf/wd-eva02-large-tagger-v3`, is
**Apache-2.0** and is downloaded from Hugging Face at runtime; no model
weights are bundled in this repository. The semantic search step uses
`intfloat/multilingual-e5-large` via fastembed, also downloaded at
runtime.

## License

MIT © SuCicada
