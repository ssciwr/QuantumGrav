"""Seal E0019 artifacts and verify all archived sizes and SHA-256 values."""
import hashlib, json, os, sys, time
from pathlib import Path

def describe(path, root):
    data=path.read_bytes()
    return {"path":str(path.relative_to(root)),"size_bytes":len(data),"sha256":hashlib.sha256(data).hexdigest()}

def main():
    root=Path(sys.argv[1]).resolve(strict=True); started=int(sys.argv[2])
    marker=root/"artifact-manifest.json"; assert not marker.exists()
    artifacts=[describe(p,root) for p in sorted(root.rglob("*")) if p.is_file()]
    size=sum(x["size_bytes"] for x in artifacts)
    assert size <= 500*1024**2 and (root/"summary.json").is_file()
    manifest={"experiment_id":"E0019","attempt":root.name,"archive_directory":str(root),
              "commands":(root/"commands.txt").read_text(),"result":"summary.json",
              "artifact_bytes":size,"artifacts":artifacts}
    encoded=(json.dumps(manifest,indent=2,allow_nan=False)+"\n").encode()
    assert size+len(encoded)<=500*1024**2
    with marker.open("xb") as f: f.write(encoded); f.flush(); os.fsync(f.fileno())
    assert marker.read_bytes()==encoded
    for item in json.loads(marker.read_bytes())["artifacts"]: assert describe(root/item["path"],root)==item
    elapsed=time.time()-started; assert elapsed<=1800
    print(f"Verified {len(artifacts)} artifacts, {size} bytes, in {elapsed:.1f} seconds")
    print(f"{hashlib.sha256(marker.read_bytes()).hexdigest()}  {marker}")
if __name__=="__main__": main()
