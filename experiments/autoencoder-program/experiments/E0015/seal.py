"""Seal E0015 outputs and verify every archived byte by read-back."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path


def describe(path, root):
    data = path.read_bytes()
    return {"path": str(path.relative_to(root)), "size_bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest()}


def main():
    root = Path(sys.argv[1]).resolve(strict=True)
    started = int(sys.argv[2])
    marker = root / "artifact-manifest.json"
    assert not marker.exists()
    for attempt in ("attempt-01", "attempt-02"):
        prior_snapshot = json.loads((root / f"preserved-{attempt}.json").read_bytes())
        prior_root = root.parent / attempt
        observed = []
        for path in sorted(prior_root.rglob("*")):
            if path.is_file():
                observed.append({"path": str(path.relative_to(prior_root)),
                                 "size_bytes": path.stat().st_size,
                                 "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        assert str(prior_root) == prior_snapshot["attempt"] and observed == prior_snapshot["files"]
    artifacts = [describe(path, root) for path in sorted(root.rglob("*")) if path.is_file()]
    size = sum(item["size_bytes"] for item in artifacts)
    assert size <= 500 * 1024**2
    assert (root / "summary.json").is_file() and (root / "paired-reference-audit.json").is_file()
    manifest = {
        "experiment_id": "E0015", "attempt": root.name,
        "archive_directory": str(root), "commands": (root / "commands.txt").read_text(),
        "input_provenance": json.loads((root / "provenance.json").read_bytes()),
        "result": "summary.json", "paired_reference_audit": "paired-reference-audit.json",
        "artifact_bytes": size, "artifacts": artifacts,
    }
    encoded = (json.dumps(manifest, indent=2, allow_nan=False) + "\n").encode()
    assert size + len(encoded) <= 500 * 1024**2
    with marker.open("xb") as file:
        file.write(encoded); file.flush(); os.fsync(file.fileno())
    readback = marker.read_bytes()
    assert readback == encoded
    for artifact in json.loads(readback)["artifacts"]:
        assert describe(root / artifact["path"], root) == artifact
    elapsed = time.time() - started
    assert elapsed <= 30 * 60
    print(f"Verified {len(artifacts)} artifacts, {size} bytes, in {elapsed:.1f} seconds")
    print(f"{hashlib.sha256(readback).hexdigest()}  {marker}")


if __name__ == "__main__":
    main()
