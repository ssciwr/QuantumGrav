"""Seal and read back the independent E0008 frozen replay archive."""

import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path("/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0008/attempt-03")
SOURCE = Path(__file__).resolve().parent


def describe(path):
    raw = path.read_bytes()
    return {"path": str(path.relative_to(ROOT)), "size_bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest()}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert Path(sys.argv[1]).resolve() == ROOT
    marker = ROOT / "artifact-manifest.json"
    assert not marker.exists()
    commands_path = ROOT / "commands.txt"
    files = sorted(path for path in ROOT.rglob("*") if path.is_file() and path != marker)
    artifacts = [describe(path) for path in files]
    expected = {
        "experiment": "E0008 independent-review replay",
        "attempt": "attempt-03",
        "archive_directory": str(ROOT),
        "commands_file": "commands.txt",
        "commands_sha256": digest(commands_path),
        "original_attempt01": "preserved; not opened or modified by this replay",
        "attempt02_manifest_sha256": "3ce4519487f83cd73843e9804267e213aea4502477837fe4eb7af88e365c6236",
        "attempt02_candidate_checkpoints": {
            "7": "d0d88b15d3d24c94b3018522bc2170a2a7941f8fc0c5105ffc9d5bb422717ece",
            "17": "b224e5fe0b39b9a8adfa45a98f9cd487ce33e40f9a1b8d0ff34021c8629cc4cb",
        },
        "locked_thresholds": {"7": 0.53, "17": 0.54},
        "source_recovery": json.loads((ROOT / "summary.json").read_bytes())["source_recovery"],
        "attempt03_runner_sha256": digest(SOURCE / "replay.py"),
        "attempt03_sealer_sha256": digest(Path(__file__).resolve()),
        "review_plan_sha256": digest(SOURCE.parent / "review-replay.md"),
        "artifact_bytes": sum(item["size_bytes"] for item in artifacts),
        "artifacts": artifacts,
    }
    encoded = (json.dumps(expected, indent=2, allow_nan=False) + "\n").encode()
    with marker.open("xb") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    fd = os.open(ROOT, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    readback = marker.read_bytes()
    assert readback == encoded
    sealed = json.loads(readback)
    assert len(sealed["artifacts"]) == len(artifacts)
    for item in sealed["artifacts"]:
        path = ROOT / item["path"]
        assert path.stat().st_size == item["size_bytes"]
        assert digest(path) == item["sha256"]
    print(json.dumps({"artifact_count": len(artifacts), "artifact_bytes": sealed["artifact_bytes"],
                      "manifest_sha256": digest(marker), "manifest": str(marker)}, indent=2))


if __name__ == "__main__":
    main()
