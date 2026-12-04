"""Independent read-back verifier for a sealed E0052 attempt."""
import hashlib, json, pathlib, sys

def sha(path):
    h=hashlib.sha256()
    with pathlib.Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def main():
    root=pathlib.Path(sys.argv[1]).resolve(strict=True)
    marker=root/'artifact-manifest.json'; raw=marker.read_bytes(); manifest=json.loads(raw)
    assert manifest['archive_directory']==str(root) and manifest['experiment_id']=='E0052'
    assert manifest['base_commit'] and manifest['launch_commit']
    assert len(manifest['artifacts'])==len({x['path'] for x in manifest['artifacts']})
    total=0
    for row in manifest['artifacts']:
        rel=pathlib.PurePosixPath(row['path']); assert not rel.is_absolute() and '..' not in rel.parts
        p=root.joinpath(*rel.parts); size=p.stat().st_size; digest=sha(p)
        assert size==row['size_bytes'] and digest==row['sha256'],(row['path'],size,digest,row)
        total+=size
    assert total==manifest['artifact_bytes'] and total+len(raw)<=500*1024**2
    print(json.dumps({'verified_artifact_count':len(manifest['artifacts']),'verified_artifact_bytes':total,'manifest_size_bytes':len(raw),'manifest_sha256':hashlib.sha256(raw).hexdigest(),'readback':'passed'},sort_keys=True))

if __name__=='__main__': main()
