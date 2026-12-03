"""Seal E0033 attempt outputs (sealer output goes to a file outside the attempt) and independently verify their archived hashes."""
import hashlib,json,os,sys,time
from pathlib import Path

def item(path,root):
    b=path.read_bytes(); return {'path':str(path.relative_to(root)),'size_bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()}

def main():
    root=Path(sys.argv[1]).resolve(strict=True); started=int(sys.argv[2]); data=Path(sys.argv[3]); marker=root/'artifact-manifest.json'; assert not marker.exists()
    arts=[item(p,root) for p in sorted(root.rglob('*')) if p.is_file() and p!=marker]; total=sum(x['size_bytes'] for x in arts)
    assert total<=500*1024**2 and (root/'summary.json').is_file()
    m={'experiment_id':'E0033','attempt':root.name,'archive_directory':str(root),'training_data_manifest':str(data/'artifact-manifest.json'),'training_data_manifest_sha256':hashlib.sha256((data/'artifact-manifest.json').read_bytes()).hexdigest(),
       'commands':(root/'commands.txt').read_text(),'result':'summary.json','artifact_bytes':total,'artifacts':arts}
    body=(json.dumps(m,indent=2,allow_nan=False)+'\n').encode(); assert total+len(body)<=500*1024**2
    with marker.open('xb') as f: f.write(body); f.flush(); os.fsync(f.fileno())
    assert marker.read_bytes()==body
    for x in json.loads(marker.read_bytes())['artifacts']: assert item(root/x['path'],root)==x
    elapsed=time.time()-started; assert elapsed<=18000
    print(f'Verified {len(arts)} artifacts, {total} bytes, in {elapsed:.1f} seconds since start')
    print(hashlib.sha256(marker.read_bytes()).hexdigest(),marker)
if __name__=='__main__': main()
