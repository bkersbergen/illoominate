"""Behavioral checks for preparation and scientific result validation."""
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from run_scalability import prepare_scaled
from summarize_scalability import check_outputs
from run_yoochoose_large import measure


class ScalabilityTests(unittest.TestCase):
    @unittest.skipUnless(os.name == 'nt', 'Windows collector')
    def test_measurement_timeout_terminates_child(self):
        children = []
        original = subprocess.Popen
        def launch(*args, **kwargs):
            child = original(*args, **kwargs)
            children.append(child)
            return child
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch('run_yoochoose_large.subprocess.Popen', side_effect=launch):
                with self.assertRaises(subprocess.TimeoutExpired):
                    measure([sys.executable, '-c', 'import time; time.sleep(10)'],
                            root / 'stdout', root / 'stderr', timeout_seconds=0.2)
            self.assertEqual(len(children), 1)
            self.assertIsNotNone(children[0].poll(), 'Timed-out child must be reaped')

    def test_preparation_preserves_splits_duplicates_and_loader_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'source'
            source.mkdir()
            (source / 'manifest.json').write_text('{}')
            train = 'SessionId\tItemId\tTime\n9\t8\t20\n9\t3\t10\n9\t8\t20\n2\t6\t5\n2\t1\t5\n'
            valid = 'SessionId\tItemId\tTime\n4\t99\t30\n4\t98\t31\n'
            (source / 'train.tsv').write_text(train)
            (source / 'valid.tsv').write_text(valid)
            prepared = root / 'new-campaign' / 'prepared'
            prepare_scaled(source, prepared)
            self.assertEqual((prepared / 'train.tsv').read_text(), '0\t1\t6\n1\t3\t8\t8\n')
            self.assertEqual((prepared / 'valid.tsv').read_text(), '0\t99\t98\n')
            self.assertEqual((source / 'train.tsv').read_text(), train)
            self.assertEqual((source / 'valid.tsv').read_text(), valid)
            metadata = json.loads((prepared / 'manifest.json').read_text())
            self.assertEqual(metadata['files']['train']['clicks'], 5)
            with self.assertRaises(FileExistsError):
                prepare_scaled(source, prepared)

    def test_noncontiguous_sessions_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'manifest.json').write_text('{}')
            (root / 'train.tsv').write_text('SessionId\tItemId\tTime\n1\t1\t1\n1\t2\t2\n2\t1\t1\n2\t2\t2\n1\t3\t3\n1\t4\t4\n')
            with self.assertRaisesRegex(AssertionError, 'contiguously'):
                prepare_scaled(root, root / 'prepared')

    def test_output_validation_rejects_large_error_nonfinite_and_missing_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            left, right = (Path(directory) / name for name in ('left', 'right'))
            def write(path, numbers):
                path.write_text(''.join(f'{i} {struct.unpack(">Q", struct.pack(">d", x))[0]:016x}\n' for i, x in enumerate(numbers)))
            write(left, [0.0, 0.5])
            write(right, [0.0, 0.5 + 1e-14])
            self.assertLess(check_outputs(left, right, 2)['max_abs'], 1e-12)
            for numbers in ([0.0, 0.6], [0.0, float('nan')], [0.0]):
                write(right, numbers)
                with self.assertRaises(AssertionError):
                    check_outputs(left, right, 2)


if __name__ == '__main__':
    unittest.main()
