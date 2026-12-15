"""anime-library-index: batch-tag a local anime image library and search it."""
from __future__ import annotations

import sys

USAGE = """usage: anime-library-index <command> [options]

commands:
  label          batch-tag images with WD EVA02-Large Tagger v3 (resumable)
  summarize      build labels.csv / summary.md / review.csv from predictions
  build-tagvec   embed the tag vocabulary for semantic search (one-time)
  search         natural-language search over the labeled library

Run `anime-library-index <command> --help` for command options.
"""


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(USAGE)
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd == "label":
        from .label import main as run
    elif cmd == "summarize":
        from .summarize import main as run
    elif cmd == "build-tagvec":
        from .build_tagvec import main as run
    elif cmd == "search":
        from .tagsearch import main as run
    else:
        print(f"unknown command: {cmd}\n\n{USAGE}", file=sys.stderr)
        return 2
    run(rest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
