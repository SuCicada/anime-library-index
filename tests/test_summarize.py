"""Run with PYTHONPATH=src python -m unittest discover -s tests."""
import csv
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from anime_library_index import summarize


FIXTURES = Path(__file__).parent / "fixtures" / "summarize"


class SummarizeTest(unittest.TestCase):
    def test_reports_from_synthetic_predictions(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "reports"
            with redirect_stdout(io.StringIO()):
                summarize.main([str(FIXTURES / "predictions.jsonl"), "--out-dir", str(out)])

            for name in ("labels.csv", "summary.md"):
                with self.subTest(report=name):
                    self.assertEqual(
                        (out / name).read_text(encoding="utf-8"),
                        (FIXTURES / name).read_text(encoding="utf-8"),
                    )

            # Margins below 0.15 are sorted by uncertainty. Exactly 0.15 is excluded.
            with (out / "review.csv").open(encoding="utf-8-sig", newline="") as stream:
                paths = [row["rel_path"] for row in csv.DictReader(stream)]
            self.assertEqual(paths, ["example/scene-01.png", "example/scene-03.png"])
