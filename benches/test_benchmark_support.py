"""Numerical acceptance and child-process lifecycle checks."""
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from benchmark_support import check_outputs, measure


class BenchmarkSupportTests(unittest.TestCase):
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
            with patch('benchmark_support.subprocess.Popen', side_effect=launch):
                with self.assertRaises(subprocess.TimeoutExpired):
                    measure([sys.executable, '-c', 'import time; time.sleep(10)'],
                            root / 'stdout', root / 'stderr', timeout_seconds=0.2)
            self.assertEqual(len(children), 1)
            self.assertIsNotNone(children[0].poll(), 'Timed-out child must be reaped')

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
