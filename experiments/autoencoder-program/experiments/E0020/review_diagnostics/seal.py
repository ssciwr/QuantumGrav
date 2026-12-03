"""Seal and independently verify the E0020 attempt-02 diagnostic supplement."""
import hashlib,json,os,sys
from pathlib import Path

def item(path,root):
    b=path.read_bytes(); return {'path':str(path.relative_to(root)),'size_bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()}
def main():
    root=Path(sys.argv[1]).resolve(strict=True); marker=root/'artifact-manifest.json'; assert not marker.exists()
    artifacts=[item(p,root) for p in sorted(root.rglob('*')) if p.is_file() and p!=marker]
    size=sum(x['size_bytes'] for x in artifacts); assert size<500*1024**2
    manifest={'experiment_id':'E0020','attempt':'attempt-02','archive_directory':str(root),'purpose':'review-requested diagnostics correction; no fits or free rollouts','commands':(root/'commands.txt').read_text(),'artifact_bytes':size,'artifacts':artifacts}
    payload=(json.dumps(manifest,indent=2,allow_nan=False)+'\n').encode()
    with marker.open('xb') as f: f.write(payload); f.flush(); os.fsync(f.fileno())
    assert marker.read_bytes()==payload
    for x in json.loads(marker.read_bytes())['artifacts']: assert item(root/x['path'],root)==x
    print(f'independently verified {len(artifacts)} files, {size} bytes')
    print(hashlib.sha256(marker.read_bytes()).hexdigest(),marker)
if __name__=='__main__': main()
