"""Seal supplemental E0014 reference replay without changing the fit archive."""
import hashlib, json, os, sys
from pathlib import Path

def describe(path, root):
    data = path.read_bytes()
    return {"path": str(path.relative_to(root)), "size_bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest()}

root = Path(sys.argv[1]).resolve(strict=True)
marker = root / "artifact-manifest.json"
assert not marker.exists()
artifacts = [describe(p, root) for p in sorted(root.rglob("*")) if p.is_file()]
size = sum(x["size_bytes"] for x in artifacts)
assert size < 500 * 1024**2
result = json.loads((root / "reference-replay.json").read_bytes())
manifest = {"experiment_id": "E0014", "supplement": "reference-audit-01",
            "archive_directory": str(root), "artifacts": artifacts,
            "artifact_bytes": size, "result": "reference-replay.json",
            "fit_archive_preserved": True,
            "input_fit_archive_manifest_sha256": result["archive_manifest_sha256"]["E0014"]}
encoded = (json.dumps(manifest, indent=2, allow_nan=False) + "\n").encode()
with marker.open("xb") as f:
    f.write(encoded); f.flush(); os.fsync(f.fileno())
assert marker.read_bytes() == encoded
for item in json.loads(marker.read_bytes())["artifacts"]:
    assert describe(root / item["path"], root) == item
print(hashlib.sha256(marker.read_bytes()).hexdigest(), marker)
