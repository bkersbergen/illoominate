"""Reject incomplete or numerically invalid evidence before publishing summaries."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from benchmark_support import sha256
from summarize_efficiency import export


class EfficiencyExportTests(unittest.TestCase):
    def fixture(self, source):
        case = dict(name='history', labels=['before', 'after'], args=[2, 100, 10])
        (source / 'campaign.json').write_text(json.dumps(dict(cases=[case], budget_seconds=30)))
        (source / 'elapsed.json').write_text(json.dumps(dict(campaign_seconds=2)))
        records = []
        for mode, repeat in [('time', 0), ('time', 1), ('alloc', 0)]:
            for label in case['labels']:
                prefix = source / f'history-{mode}-{repeat}-{label}'
                prefix.with_suffix('.bits').write_text('0 0000000000000000\n1 3fe0000000000000\n')
                for suffix in ('.stdout', '.stderr'):
                    prefix.with_suffix(suffix).write_text('raw evidence\n')
                row = dict(case='history', mode=mode, repeat=repeat, label=label,
                           phases=[dict(phase='combined', seconds=1, allocations=3,
                                        allocated_bytes=32, peak_extra_live_bytes=24)],
                           update_seconds=0.75, check_seconds=0.25, errors=[0.01],
                           peak_working_set_bytes=1024, peak_commit_bytes=2048,
                           output_sha256=sha256(prefix.with_suffix('.bits')))
                prefix.with_suffix('.json').write_text(json.dumps(row))
                records.append(row)
        (source / 'records.json').write_text(json.dumps(records))
        return records

    def test_complete_campaign_exports_all_runs_and_comparisons(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)
            self.fixture(source)
            with contextlib.redirect_stdout(io.StringIO()):
                export(source, source / 'export')
            comparisons = json.loads((source / 'export/comparisons.json').read_text())
            self.assertEqual(len(comparisons), 7)
            self.assertTrue(all(row['max_abs'] == 0 for row in comparisons))
            self.assertTrue((source / 'export/raw-logs.json.gz').is_file())

    def test_separate_history_phases_require_convergence_result(self):
        for errors, accepted in [([0.01], True), ([], False)]:
            with tempfile.TemporaryDirectory() as folder:
                source = Path(folder)
                records = self.fixture(source)
                for row in records:
                    row.pop('update_seconds')
                    row.pop('check_seconds')
                    phase = row['phases'][0]
                    row['phases'] = [dict(phase, phase=name) for name in ('history', 'convergence')]
                    row['errors'] = errors
                    prefix = source / f"history-{row['mode']}-{row['repeat']}-{row['label']}"
                    prefix.with_suffix('.json').write_text(json.dumps(row))
                (source / 'records.json').write_text(json.dumps(records))
                if accepted:
                    with contextlib.redirect_stdout(io.StringIO()):
                        export(source, source / 'export')
                else:
                    with self.assertRaises(AssertionError):
                        export(source, source / 'export')
                    self.assertFalse((source / 'export').exists())

    def test_changed_vector_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)
            self.fixture(source)
            (source / 'history-time-0-after.bits').write_text('0 0000000000000000\n')
            with self.assertRaises(AssertionError):
                export(source, source / 'export')
            self.assertFalse((source / 'export').exists())

    def test_missing_convergence_result_is_rejected_even_with_matching_vector(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)
            records = self.fixture(source)
            records[0]['errors'] = []
            (source / 'history-time-0-before.json').write_text(json.dumps(records[0]))
            (source / 'records.json').write_text(json.dumps(records))
            with self.assertRaises(AssertionError):
                export(source, source / 'export')
            self.assertFalse((source / 'export').exists())


if __name__ == '__main__':
    unittest.main()
