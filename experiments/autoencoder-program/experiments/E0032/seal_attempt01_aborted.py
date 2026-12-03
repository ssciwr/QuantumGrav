"""Seal E0032 attempt-01 as aborted-at-cap-seed-17 (amendment step 1).
Variant of seal.py: the elapsed-time assertion is skipped and the change recorded in the manifest.
Everything existing is listed and read back; nothing else is added. Output goes to the terminal only."""
import hashlib,json,os,sys
from pathlib import Path

def item(path,root):
    b=path.read_bytes(); return {'path':str(path.relative_to(root)),'size_bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()}

def main():
    root=Path(sys.argv[1]).resolve(strict=True); marker=root/'artifact-manifest.json'; assert not marker.exists() and root.name=='attempt-01'
    arts=[item(p,root) for p in sorted(root.rglob('*')) if p.is_file() and p!=marker]; total=sum(x['size_bytes'] for x in arts)
    assert total<=500*1024**2 and (root/'summary.json').is_file()
    m={'experiment_id':'E0032','attempt':root.name,'status':'aborted-at-cap-seed-17','archive_directory':str(root),
       'sealer_variant':'seal_attempt01_aborted.py: identical to seal.py except the elapsed-time assertion (elapsed<=1800) is skipped, because the attempt was stopped by the 1,740 s kill timer at seed 17 epoch 1420 (amendment.md).',
       'note':'seed 7 complete (fit, identity checks, scoring); seed 17 partial (preflight.json, fit/ema_selected_internal/ only); summary.json is the partial summary written after seed 7; no result for seed 17.',
       'commands':(root/'commands.txt').read_text(),'result':'summary.json (partial, seed 7 only)','artifact_bytes':total,'artifacts':arts}
    data=(json.dumps(m,indent=2,allow_nan=False)+'\n').encode(); assert total+len(data)<=500*1024**2
    with marker.open('xb') as f: f.write(data); f.flush(); os.fsync(f.fileno())
    assert marker.read_bytes()==data
    for x in json.loads(marker.read_bytes())['artifacts']: assert item(root/x['path'],root)==x
    now=sorted(str(p.relative_to(root)) for p in root.rglob('*') if p.is_file() and p!=marker); assert now==[x['path'] for x in arts]
    print(f'Verified {len(arts)} artifacts, {total} bytes (status aborted-at-cap-seed-17)'); print(hashlib.sha256(data).hexdigest(),marker)
if __name__=='__main__': main()
