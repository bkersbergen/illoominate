"""The published summary must reject incomplete or unconverged campaigns."""
import contextlib
import csv
import gzip
import io
import json
import tempfile
import unittest
from pathlib import Path

from prepare_yoochoose import sha256
from summarize_yoochoose_large import summarize


class ExportTests(unittest.TestCase):
    def fixture(self, source, threshold=0.0, converged=False):
        case = dict(name="small", training=2, validation=1, iterations=120,
                    workers=4, m=500, k=50, threshold=threshold, seed=42)
        (source / "campaign.json").write_text(json.dumps({"matrix": [case]}))
        for mode in ("time", "alloc"):
            pair = dict(passed=True, both_converged=converged,
                        actual_iterations=120, max_absolute_error=0.0)
            (source / f"small-{mode}-0-equivalence.json").write_text(json.dumps(pair))
            for revision, seconds in (("main", 4.0), ("feature", 3.0)):
                stem = source / f"small-{mode}-0-{revision}"
                stem.with_suffix(".bits").write_text("0 0000000000000000\n1 3f1a36e2eb1c432d\n")
                record = dict(case=case, revision=revision, mode=mode, repeat=0,
                              end_to_end_s=seconds, peak_working_set_bytes=2**30,
                              compute_s=seconds - 0.1, process_wall_s=seconds + 0.1,
                              peak_commit_bytes=2**30, actual_iterations=120,
                              alloc_calls=100 if revision == "main" else 50,
                              requested_bytes=1024, peak_extra_live_bytes=512,
                              output_sha256=sha256(stem.with_suffix(".bits")))
                stem.with_suffix(".json").write_text(json.dumps(record))
                for suffix in ("stdout", "stderr"):
                    stem.with_suffix("." + suffix).write_text("retained evidence\n")

    def test_complete_campaign_exports_absolute_times_and_all_records(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            self.fixture(source)
            destination = source / "export"
            with contextlib.redirect_stdout(io.StringIO()):
                summarize(source, destination, 1)
            self.assertIn("| small | 4.0 | 3.0 | 25.0% |", (destination / "table.md").read_text())
            self.assertEqual(len(json.loads((destination / "records.json").read_text())), 4)
            self.assertEqual(len((destination / "repeatability.csv").read_text().splitlines()), 3)

    def test_missing_repeats_and_capped_convergence_cannot_be_published(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            self.fixture(source)
            destination = source / "export"
            with self.assertRaises(FileNotFoundError):
                summarize(source, destination, 3)
            self.assertFalse(destination.exists())
            self.fixture(source, threshold=0.05, converged=False)
            with self.assertRaisesRegex(AssertionError, "Capped runs"):
                summarize(source, destination, 1)
            self.assertFalse(destination.exists())

    def test_export_recomputes_equivalence_instead_of_trusting_saved_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            self.fixture(source)
            stem = source / "small-time-0-feature"
            stem.with_suffix(".bits").write_text("0 3f1a36e2eb1c432d\n1 3f1a36e2eb1c432d\n")
            record = json.loads(stem.with_suffix(".json").read_text())
            record["output_sha256"] = sha256(stem.with_suffix(".bits"))
            stem.with_suffix(".json").write_text(json.dumps(record))
            with self.assertRaisesRegex(AssertionError, "Paired attribution tolerance"):
                summarize(source, source / "export", 1)
            self.assertFalse((source / "export").exists())

    def test_partial_export_retains_original_matrix_and_marks_missing_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            self.fixture(source)
            campaign_path = source / "campaign.json"
            campaign = json.loads(campaign_path.read_text())
            campaign["matrix"].append({**campaign["matrix"][0], "name": "unfinished"})
            campaign_path.write_text(json.dumps(campaign))
            (source / "unfinished-time-0-main.stderr").write_text("interrupted progress only")
            destination = source / "export"
            with contextlib.redirect_stdout(io.StringIO()):
                summarize(source, destination, 1, completed_only=True)
            self.assertEqual(json.loads((destination / "campaign.json").read_text()), campaign)
            metadata = json.loads((destination / "export.json").read_text())
            self.assertFalse(metadata["complete"])
            self.assertEqual(metadata["included_cases"], ["small"])
            with (destination / "coverage.csv").open(newline="") as stream:
                coverage = list(csv.DictReader(stream))
            self.assertEqual([row["status"] for row in coverage], ["complete", "incomplete"])
            self.assertEqual(coverage[1]["completed_runs"], "0")
            self.assertEqual(coverage[1]["expected_runs"], "4")
            partial_logs = json.loads(gzip.decompress((destination / "incomplete-logs.json.gz").read_bytes()))
            self.assertEqual(partial_logs, {"unfinished-time-0-main.stderr": "interrupted progress only"})
            self.fixture(source, threshold=0.05, converged=False)
            with self.assertRaisesRegex(AssertionError, "Capped runs"):
                summarize(source, source / "rejected", 1, completed_only=True)
            self.assertFalse((source / "rejected").exists())


if __name__ == "__main__":
    unittest.main()
