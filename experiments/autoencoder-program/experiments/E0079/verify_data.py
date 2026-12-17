"""Read-back of a sealed E0079 data directory: every artifact's size and SHA-256 against its artifact-manifest.json; prints the manifest digest. Usage: verify_data.py DATA_DIR"""
import hashlib, json, pathlib, sys
def sha(p):
    h = hashlib.sha256()
    with pathlib.Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()
d = pathlib.Path(sys.argv[1]).resolve(strict=True); raw = (d / 'artifact-manifest.json').read_bytes(); m = json.loads(raw)
for x in m['artifacts']: assert (d / x['path']).stat().st_size == x['size_bytes'] and sha(d / x['path']) == x['sha256'], x
assert m['count'] == 6144 and m['atoms'] == 64 and len(m['graphs']) == 6144
print(json.dumps({'dir': str(d), 'manifest_sha256': hashlib.sha256(raw).hexdigest(), 'base_seed': m['base_seed'], 'readback': 'passed', 'all_checks_1_to_4_passed': all(v.get('passed', True) for v in m['data_checks_summary'].values() if isinstance(v, dict) and 'passed' in v)}))
