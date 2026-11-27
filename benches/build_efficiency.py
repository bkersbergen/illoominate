"""Pinned isolated release builds for before/after efficiency experiments."""
import argparse
import io
import json
import os
import shutil
import subprocess
import zipfile
from pathlib import Path
from prepare_yoochoose import sha256


def build(root, label, revision, harness, target):
    repo = Path(__file__).resolve().parent.parent
    destination = root / label
    destination.mkdir(parents=True)
    ref = subprocess.check_output(['git', 'rev-parse', 'HEAD' if revision == 'working' else revision], text=True).strip()
    if revision == 'working':
        shutil.copytree(repo / 'src', destination / 'src')
    else:
        archive = subprocess.check_output(['git', 'archive', '--format=zip', ref, 'src'])
        with zipfile.ZipFile(io.BytesIO(archive)) as source:
            source.extractall(destination)
    (destination / 'benches').mkdir()
    for name in (harness, 'scalability_support.rs'):
        shutil.copyfile(repo / 'benches' / name, destination / 'benches' / name)
    manifest = (repo / 'Cargo.toml').read_text().split('[[bench]]')[0]
    manifest += '\n[[bench]]\nname="efficiency"\nharness=false\npath=' + json.dumps('benches/' + harness) + '\n'
    (destination / 'Cargo.toml').write_text(manifest)
    shutil.copyfile(repo / 'benches/yoochoose-results/Cargo.lock', destination / 'Cargo.lock')
    env = dict(os.environ, CARGO_TARGET_DIR=str(target))
    subprocess.run(['cargo', 'clean', '--release', '--manifest-path', str(destination / 'Cargo.toml'), '-p', 'illoominate'], env=env, check=True, capture_output=True)
    for mode in ('time', 'alloc'):
        command = ['cargo', 'rustc', '--release', '--offline', '--locked', '--manifest-path', str(destination / 'Cargo.toml'), '--bench', 'efficiency', '--']
        if harness in ('benchmark_cumulative.rs', 'benchmark_cumulative_history.rs') and (destination / 'src/importance/mc_history.rs').exists():
            command += ['--cfg', 'cumulative_feature']
        if mode == 'alloc':
            command += ['--cfg', 'yoochoose_alloc']
        command += ['-o', str(destination / (mode + '.exe'))]
        with (destination / (mode + '.build.log')).open('w') as log:
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    metadata = {'base_revision': ref, 'working_snapshot': revision == 'working',
                'rustc': subprocess.check_output(['rustc', '-Vv'], text=True),
                'files': {str(p.relative_to(destination)): sha256(p) for folder in ('src', 'benches') for p in sorted((destination / folder).rglob('*.rs'))},
                'lock_sha256': sha256(destination / 'Cargo.lock'), 'manifest_sha256': sha256(destination / 'Cargo.toml'),
                'binaries': {p.name: sha256(p) for p in sorted(destination.glob('*.exe'))}}
    (destination / 'build.json').write_text(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('label')
    parser.add_argument('--revision', default='working')
    parser.add_argument('--harness', default='benchmark_history_updates.rs')
    parser.add_argument('--target', type=Path, required=True)
    args = parser.parse_args()
    build(args.root.resolve(), args.label, args.revision, args.harness, args.target.resolve())
