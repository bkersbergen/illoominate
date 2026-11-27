"""Behavioral checks for the full-archive benchmark's dataset contract."""
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from prepare_yoochoose_full import prepare


class FullArchiveTests(unittest.TestCase):
    def archive(self, root, rows):
        source = root / "clicks.zip"
        with zipfile.ZipFile(source, "w") as archive:
            archive.writestr("yoochoose-clicks.dat", "\n".join(rows) + "\n")
        return source

    def test_complete_sessions_chronology_cutoff_and_repeated_items(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.archive(root, [
                "8,2014-09-24T00:00:02.000Z,20,0",
                "8,2014-09-24T00:00:01.000Z,10,0",
                "1,2014-09-23T00:00:00.000Z,30,0",
                "1,2014-09-23T00:00:00.000Z,40,0",
                "3,2014-09-24T00:00:00.000Z,99,0",
                "9,2014-09-24T23:59:59.999Z,50,0",
                "9,2014-09-25T00:00:00.000Z,50,0",
            ])
            original = source.read_bytes()
            output = root / "prepared"
            prepare(source, output)
            self.assertEqual((output / "train.tsv").read_text(), "0\t30\t40\n1\t10\t20\n")
            self.assertEqual((output / "valid.tsv").read_text(), "0\t50\t50\n")
            metadata = json.loads((output / "manifest.json").read_text())
            self.assertEqual(metadata["raw_clicks"], 7)
            self.assertEqual(metadata["eligible_sessions"], 3)
            self.assertEqual(metadata["excluded_singletons"], 1)
            self.assertEqual(source.read_bytes(), original)
            with self.assertRaises(FileExistsError):
                prepare(source, output)

    def test_noncontiguous_session_groups_fail_instead_of_splitting_sessions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.archive(root, [
                "1,2014-09-24T00:00:00.000Z,10,0",
                "2,2014-09-24T00:00:00.000Z,20,0",
                "1,2014-09-24T00:00:01.000Z,30,0",
            ])
            import sqlite3
            with self.assertRaises(sqlite3.IntegrityError):
                prepare(source, root / "prepared")
            self.assertFalse((root / "prepared/manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
