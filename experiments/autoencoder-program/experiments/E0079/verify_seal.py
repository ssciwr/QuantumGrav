"""Independent read-back verifier for a sealed E0079 attempt directory. Usage: verify_seal.py DIR"""
import hashlib, json, pathlib, sys


def sha(path):
    h = hashlib.sha256()
    with pathlib.Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def main():
    root = pathlib.Path(sys.argv[1]).resolve(strict=True); raw = (root / 'artifact-manifest.json').read_bytes(); m = json.loads(raw)
    assert m['archive_directory'] == str(root) and m['experiment_id'] == 'E0079' and m['base_commit'] and m['launch_commit'] and len(m['train_extra_04_manifest_sha256']) == 64 and len(m['train_extra_05_manifest_sha256']) == 64
    assert len(m['artifacts']) == len({x['path'] for x in m['artifacts']})
    total = 0
    for row in m['artifacts']:
        rel = pathlib.PurePosixPath(row['path']); assert not rel.is_absolute() and '..' not in rel.parts
        p = root.joinpath(*rel.parts); size = p.stat().st_size; d = sha(p); assert size == row['size_bytes'] and d == row['sha256'], (row['path'], size, d)
        total += size
    assert total == m['artifact_bytes']
    print(json.dumps({'verified_artifact_count': len(m['artifacts']), 'verified_artifact_bytes': total, 'manifest_sha256': hashlib.sha256(raw).hexdigest(), 'status': m['status'], 'readback': 'passed'}, sort_keys=True))


if __name__ == '__main__': main()
