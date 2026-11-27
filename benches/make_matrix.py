"""Materialize portable full or smoke campaign matrices outside the checkout."""
import argparse
import json
from pathlib import Path


def matrix(kind, cohorts, smoke, labels):
    template = Path(__file__).with_name(kind + '-matrix.json')
    cases = json.loads(template.read_text())
    if smoke:
        cases = [{'name': kind + '-smoke', 'labels': labels,
                  'args': [2048, 8, 4] if kind == 'otto' else [128, 101, 3]}]
        if kind == 'otto':
            cases[0]['inputs'] = ['train.tsv', 'valid.tsv']
    for case in cases:
        case['labels'] = labels
        if 'inputs' in case:
            if cohorts is None:
                raise ValueError('--cohorts is required for OTTO')
            case['inputs'] = [str((cohorts / name).resolve()) for name in case['inputs']]
            for path in case['inputs']:
                if not Path(path).is_file():
                    raise FileNotFoundError(path)
    return cases


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=['otto', 'history'])
    parser.add_argument('output', type=Path)
    parser.add_argument('--cohorts', type=Path)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--labels', nargs=2, default=['main', 'integration'])
    args = parser.parse_args()
    args.output.write_text(json.dumps(matrix(args.kind, args.cohorts, args.smoke, args.labels), indent=2) + '\n')
