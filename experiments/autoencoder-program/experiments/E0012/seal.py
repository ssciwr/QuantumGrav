"""Seal E0012's external attempt and independently verify every archived file."""
import argparse, hashlib, json
from pathlib import Path

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',required=True,type=Path); out=p.parse_args().output.resolve(strict=True)
    manifest_path=out/'artifact-manifest.json'
    artifacts=[]
    for path in sorted(x for x in out.rglob('*') if x.is_file() and x!=manifest_path):
        rel=path.relative_to(out).as_posix(); artifacts.append({'path':rel,'size_bytes':path.stat().st_size,'sha256':sha(path)})
    manifest={'experiment_id':'E0012','attempt':out.name,'archive_directory':str(out),
      'launch_head':'70f4a5f4dd9acc26f0b3591ed5784cc561e68ca9','artifacts':artifacts}
    data=(json.dumps(manifest,indent=2,sort_keys=True)+'\n').encode(); manifest_path.write_bytes(data)
    readback=json.loads(manifest_path.read_bytes()); assert readback==manifest
    for item in readback['artifacts']:
        path=out/item['path']; assert path.stat().st_size==item['size_bytes'] and sha(path)==item['sha256'],item['path']
    print(json.dumps({'manifest':str(manifest_path),'sha256':sha(manifest_path),'artifact_count':len(artifacts),
      'artifact_bytes':sum(x['size_bytes'] for x in artifacts),'independent_readback':'passed'},indent=2))

if __name__=='__main__': main()
