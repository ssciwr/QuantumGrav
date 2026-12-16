"""Seal an E0078 attempt directory: artifact-manifest.json over every file except pipeline-status.json and pipeline.log
(they change after sealing). Usage: seal.py DIR [--failed]. Refuses to overwrite an existing manifest."""
import hashlib, json, os, pathlib, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import e0078_base as B

EXCLUDE = {'pipeline-status.json', 'pipeline.log', 'artifact-manifest.json', '.pipeline-status.tmp'}


def main():
    root = pathlib.Path(sys.argv[1]).resolve(strict=True); failed = '--failed' in sys.argv
    mp = root / 'artifact-manifest.json'; assert not mp.exists(), 'manifest exists'
    rows = []
    skip = [] if root.name.startswith('smoke-test') else [d for d in root.iterdir() if d.is_dir() and d.name.startswith('smoke-test')]   # the main seal leaves the separately sealed smoke test out
    for p in sorted(root.rglob('*')):
        if not p.is_file() or p.name in EXCLUDE or any(d in p.parents for d in skip): continue
        rows.append({'path': p.relative_to(root).as_posix(), 'size_bytes': p.stat().st_size, 'sha256': B.sha(p)})
    total = sum(r['size_bytes'] for r in rows); assert total <= 1024 ** 3, ('artifact cap 1 GiB', total)
    states = {r['path']: r['sha256'] for r in rows if r['path'].endswith('.pt')}
    m = {'experiment_id': 'E0078', 'attempt': 'attempt-01', 'archive_directory': str(root), 'status': 'failed_sealed' if failed else 'sealed', 'plan_sha256': B.PLAN_SHA,
         'base_commit': B.LAUNCH_COMMIT, 'launch_commit': B.LAUNCH_COMMIT, 'sealed_utc': B.utc(), 'artifact_bytes': total, 'artifacts': rows,
         'checkpoint_and_resumable_state_sha256': states,
         'averaged_checkpoint_sha256': {p: h for p, h in states.items() if p.endswith('tail_average/checkpoint.pt')},
         'excluded_from_seal': sorted(EXCLUDE) + ([] if root.name.startswith('smoke-test') else [d.name + '/ (sealed separately)' for d in skip])}
    data = (json.dumps(m, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    with mp.open('xb') as f: f.write(data); f.flush(); os.fsync(f.fileno())
    print(json.dumps({'artifact_count': len(rows), 'artifact_bytes': total, 'manifest_sha256': hashlib.sha256(data).hexdigest(), 'status': m['status']}))


if __name__ == '__main__': main()
