import json
from pathlib import Path
import tempfile
import unittest
from prepare_otto import click_session, prepare


class OttoPreparationTests(unittest.TestCase):
    def test_click_order_retains_ties_duplicates_and_ignores_other_events(self):
        events = [{'ts': t, 'aid': aid, 'type': kind} for t, aid, kind in
                  [(3, 9, 'clicks'), (1, 8, 'clicks'), (1, 7, 'clicks'),
                   (2, 4, 'orders'), (3, 9, 'clicks')]]
        self.assertEqual([aid for _, _, aid in click_session({'events': events})], [8, 7, 9, 9])

    def test_temporal_split_excludes_crossers_and_keeps_complete_sessions(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / 'source.jsonl'
            sessions = [(1, [(2, 7), (1, 7)]), (2, [(10, 9), (11, 8)]),
                        (3, [(9, 1), (10, 2)]), (4, [(1, 1)])]
            source.write_text(''.join(json.dumps({'session': key, 'events': [
                {'ts': ts, 'aid': aid, 'type': 'clicks'} for ts, aid in rows]}) + '\n'
                for key, rows in sessions))
            original = source.read_bytes()
            result = prepare(source, root / 'data', 10)
            self.assertEqual((root / 'data/train.tsv').read_text(), '0\t7\t7\n')
            self.assertEqual((root / 'data/valid.tsv').read_text(), '0\t9\t8\n')
            self.assertEqual(result['counts']['excluded_boundary_crossing_sessions'], 1)
            self.assertEqual(result['counts']['excluded_fewer_than_two_clicks'], 1)
            self.assertEqual(result['validation_items_unseen_in_train'], 2)
            self.assertEqual(result['files']['train']['click_timestamp_min_max'], [1, 2])
            self.assertEqual(source.read_bytes(), original)
            with self.assertRaises(FileExistsError):
                prepare(source, root / 'data', 10)


if __name__ == '__main__':
    unittest.main()
