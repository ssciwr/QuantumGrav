"""Seal E0032 attempt-02 outputs (sealer output goes to a file outside the attempt) and independently verify their archived hashes."""
import hashlib,json,os,sys,time
from pathlib import Path

def item(path,root):
    b=path.read_bytes(); return {'path':str(path.relative_to(root)),'size_bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()}

def main():
    root=Path(sys.argv[1]).resolve(strict=True); started=int(sys.argv[2]); marker=root/'artifact-manifest.json'; assert not marker.exists()
    arts=[item(p,root) for p in sorted(root.rglob('*')) if p.is_file() and p!=marker]; total=sum(x['size_bytes'] for x in arts)
    assert total<=500*1024**2 and (root/'summary.json').is_file()
    m={'experiment_id':'E0032','attempt':root.name,'attempt01_manifest_sha256':'2568e1215805384c0bb4011d5efc4919292cac4cd6cb8e4e3866f52ab8021ad0','note':'attempt-02 fits seed 17 only; seed 7 is loaded from the sealed attempt-01 (aborted-at-cap-seed-17) per amendment.md','archive_directory':str(root),'commands':(root/'commands.txt').read_text(),'result':'summary.json','artifact_bytes':total,'artifacts':arts}
    data=(json.dumps(m,indent=2,allow_nan=False)+'\n').encode(); assert total+len(data)<=500*1024**2
    with marker.open('xb') as f: f.write(data); f.flush(); os.fsync(f.fileno())
    assert marker.read_bytes()==data
    for x in json.loads(marker.read_bytes())['artifacts']: assert item(root/x['path'],root)==x
    elapsed=time.time()-started; assert elapsed<=1800
    print(f'Verified {len(arts)} artifacts, {total} bytes, in {elapsed:.1f} seconds')
    print(hashlib.sha256(marker.read_bytes()).hexdigest(),marker)
if __name__=='__main__': main()
