"""Check reports when no images were successfully labeled."""

import csv
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from anime_library_index import summarize


class EmptySummaryTest(unittest.TestCase):
    def test_no_successful_predictions(self):
        for data, errors in (("", 0), ('{"error": "unreadable"}\n' * 2, 2)):
            with self.subTest(errors=errors), TemporaryDirectory() as tmp:
                out = Path(tmp)
                predictions = out / "predictions.jsonl"
                predictions.write_text(data, encoding="utf-8")

                with redirect_stdout(io.StringIO()):
                    summarize.main([str(predictions), "--out-dir", tmp])

                summary = (out / "summary.md").read_text(encoding="utf-8")
                self.assertIn(f"0 images, {errors} errors", summary)

                for name in ("labels.csv", "review.csv"):
                    with (out / name).open(
                        encoding="utf-8-sig", newline=""
                    ) as stream:
                        reader = csv.DictReader(stream)
                        self.assertIn("rel_path", reader.fieldnames or [], name)
                        self.assertEqual(list(reader), [], name)
                        