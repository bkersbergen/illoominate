"""Bounded phase-separated scalability campaign (Windows collector).

Snapshot builds and raw outputs live in an explicit NEW temporary directory.
Prepares the supplied scaled session dataset without altering inputs.
"""
import argparse, csv, json, math, os, subprocess, time
from pathlib import Path
from prepare_yoochoose_builds import prepare
from prepare_yoochoose import sha256
from run_yoochoose_large import measure
from run_yoochoose import values, compare


def build(root, target, main='main', feature='HEAD'):
    prepare(root, Path(__file__).with_name('yoochoose-results') / 'Cargo.lock', main, feature)
    repo = Path(__file__).resolve().parent.parent
    metadata = json.loads((root/'build-manifest.json').read_text())
    metadata['scalability_harness_sha256'] = sha256(repo/'benches/benchmark_scalability.rs')
    metadata['history_sha256'] = sha256(repo/'src/importance/mc_history.rs')
    metadata['rustc'] = subprocess.check_output(['rustc','-Vv'], text=True)
    metadata['binaries'] = {}
    assert sha256(root/'feature/src/importance/mc_history.rs') == metadata['history_sha256'], 'Checkout history must match selected feature revision'
    env = dict(os.environ, CARGO_TARGET_DIR=str(target))
    for revision in ('main','feature'):
        manifest = root/revision/'Cargo.toml'
        manifest.write_text(manifest.read_text().replace('benchmark_yoochoose','benchmark_scalability'))
        subprocess.run(['cargo','clean','--release','--manifest-path',str(manifest),'-p','illoominate'], env=env, check=True, capture_output=True)
        for mode in ('time','alloc'):
            command = ['cargo','rustc','--release','--offline','--locked','--manifest-path',str(manifest),'--bench','benchmark_scalability','--']
            if revision == 'feature': command += ['--cfg','feature_history']
            if mode == 'alloc': command += ['--cfg','yoochoose_alloc']
            command += ['-o', str(root/f'{revision}-{mode}.exe')]
            with (root/f'{revision}-{mode}.build.log').open('w') as log:
                subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            binaries = list(root.glob(f'{revision}-{mode}*.exe'))
            assert len(binaries)==1
            metadata['binaries'][binaries[0].name] = sha256(binaries[0])
    (root/'build-manifest.json').write_text(json.dumps(metadata,indent=2))


def prepare_scaled(source, destination):
    """Preserve splits/items; order events as SessionDataset::new does."""
    destination.mkdir(parents=True)
    metadata = {'source_manifest': json.loads((source/'manifest.json').read_text()), 'files': {}}
    for split in ('train', 'valid'):
        path = source/f'{split}.tsv'
        ordered = []
        seen = set()
        def retain(key, events):
            assert key not in seen, 'Input must group each session contiguously'
            seen.add(key)
            assert len(events) >= 2
            events.sort()  # (rounded timestamp, item ID), matching Rust loader
            ordered.append((events[-1][0], key, [item for _,item in events]))
        with path.open() as stream:
            reader = csv.DictReader(stream, delimiter='\t')
            current = None
            events = []
            for row in reader:
                key = int(row['SessionId'])
                if current is not None and key != current:
                    retain(current, events)
                    events = []
                current = key
                timestamp = float(row['Time'])
                assert timestamp >= 0 and timestamp.is_integer(), 'Expected integral nonnegative timestamps'
                events.append((int(timestamp), int(row['ItemId'])))
            if current is not None:
                retain(current, events)
        ordered.sort(key=lambda row: row[:2])
        prepared = destination/f'{split}.tsv'
        with prepared.open('w') as out:
            for rank, (_,_,items) in enumerate(ordered):
                out.write('\t'.join(map(str,[rank,*items]))+'\n')
        metadata['files'][split] = {'source_sha256':sha256(path), 'sha256':sha256(prepared),
            'sessions':len(ordered), 'clicks':sum(len(row[2]) for row in ordered)}
    (destination/'manifest.json').write_text(json.dumps(metadata,indent=2))


def run(root, data, output, budget, history_only=False):
    output.mkdir()
    started=time.monotonic()
    builds=root/'builds'
    cases=[('train-65k',65536,512,0), ('train-262k',262144,512,0),
           ('train-1m',1048576,512,0), ('train-full',2375300,512,0),
           ('valid-2k',262144,2048,0), ('valid-8k',262144,8192,0),
           ('valid-32k',262144,32768,0), ('history-100',8192,32,100),
           ('history-1000',8192,32,1000), ('history-32k-1000',32768,32,1000)]
    if history_only:
        cases = [('replay-65k-100',65536,32768,100),
                 ('replay-65k-1000',65536,32768,1000),
                 ('replay-262k-1000',262144,512,1000)]
    identity={'build':json.loads((builds/'build-manifest.json').read_text()),'cases':cases,'workers':4,'seed':42,'m':500,'k':50,'budget_seconds':budget,'data':{}}
    identity['data'] = {'manifest':json.loads((data/'manifest.json').read_text()), 'hashes':{split:sha256(data/f'{split}.tsv') for split in ('train','valid')}}
    for split, digest in identity['data']['hashes'].items():
        assert digest == identity['data']['manifest']['files'][split]['sha256']
    for name, digest in identity['build']['binaries'].items():
        assert sha256(builds/name) == digest
    (output/'campaign.json').write_text(json.dumps(identity,indent=2))
    records=[]; equivalence=[]
    for name,n,v,h in cases:
        for mode,repeat in [('time',0),('time',1),('alloc',0)]:
            paths={}
            for revision in (('main','feature') if repeat%2==0 else ('feature','main')):
                if time.monotonic()-started>budget: raise RuntimeError('Campaign budget exhausted; completed records retained')
                prefix=output/f'{name}-{mode}-{repeat}-{revision}'
                binary=next(builds.glob(f'{revision}-{mode}*.exe'))
                bits=prefix.with_suffix('.bits'); paths[revision]=bits
                command=[str(binary),str(data/'train.tsv'),str(data/'valid.tsv'),str(n),str(v),str(h),str(bits),'4']
                print('START',prefix.name,flush=True)
                record={'case':name,'dataset':'scaled-local-100x-10x-items','training':n,'validation':v,'history_length':h,'mode':mode,'repeat':repeat,'revision':revision,'command':command}
                record.update(measure(command,prefix.with_suffix('.stdout'),prefix.with_suffix('.stderr'), min(180, budget-(time.monotonic()-started))))
                record['output_sha256']=sha256(bits)
                record['phases']=[]; record['errors']=[]
                for line in prefix.with_suffix('.stdout').read_text().splitlines():
                    row=line.split(',')
                    if row[0]=='phase': record['phases'].append(dict(zip(['phase','seconds','allocations','allocated_bytes','peak_extra_live_bytes'],[row[1],float(row[2]),*map(int,row[3:])])) )
                    elif row[0]=='error': record['errors'].append(float(row[1]))
                    elif row[0]=='workload': record['training_queries']=int(row[3]);record['validation_queries']=int(row[4])
                prefix.with_suffix('.json').write_text(json.dumps(record,indent=2))
                records.append(record)
                (output/'records.json').write_text(json.dumps(records,indent=2))
                print('DONE',round(record['process_wall_s'],2),flush=True)
            left,right=[values(paths[r]) for r in ('main','feature')]
            assert len(left) == len(right) == n
            result=dict(zip(['unequal','max_abs','max_ulp'],compare(left,right)))
            equivalence.append({'case':name,'mode':mode,'repeat':repeat,**result})
            assert result['max_abs']<=1e-12, result
            paired=[r for r in records if r['case']==name and r['mode']==mode and r['repeat']==repeat]
            if h:
                assert all(len(r['errors']) == 3 and all(map(math.isfinite, r['errors'])) for r in paired)
                assert max(abs(a-b) for a,b in zip(paired[0]['errors'],paired[1]['errors']))<=1e-12
            (output/'equivalence.json').write_text(json.dumps(equivalence,indent=2))
    (output/'elapsed.json').write_text(json.dumps({'campaign_seconds':time.monotonic()-started}))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['build', 'prepare', 'run'])
    parser.add_argument('root', type=Path)
    parser.add_argument('--target', type=Path)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--budget', type=int, default=1500)
    parser.add_argument('--main', default='main')
    parser.add_argument('--feature', default='HEAD')
    parser.add_argument('--history-only', action='store_true', help='Nonzero contribution history fixtures; separate output directory')
    args = parser.parse_args()
    root = args.root.resolve()
    if args.command == 'build':
        if args.target is None: parser.error('build requires --target')
        build(root/'builds', args.target.resolve(), args.main, args.feature)
    elif args.command == 'prepare':
        if args.source is None: parser.error('prepare requires --source')
        prepare_scaled(args.source.resolve(), root/'data')
    else:
        run(root, root/'data', root/('campaign-history' if args.history_only else 'campaign-scaled'), args.budget, args.history_only)
