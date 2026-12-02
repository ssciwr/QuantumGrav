"""Independent development replay and paired contrasts for E0015 references."""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

E0011_MANIFEST_SHA = "7a3e28a718ab45bf42570ac8d7bd2ee54e4f5885de1288869a4a460c3331705d"
E0013_MANIFEST_SHA = "3b57506401edd5c5821da4cebd5d79550750e3a57c3c7fc3d472c7cebd100f63"
BOOTSTRAP_SEED = 20261202
RESAMPLES = 10_000


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def verify_manifest(root, expected_sha):
    path = root / "artifact-manifest.json"
    assert digest(path) == expected_sha
    manifest = read_json(path)
    files = {item["path"]: item for item in manifest["artifacts"]}
    for relative, item in files.items():
        target = root / relative
        assert target.stat().st_size == item["size_bytes"]
        assert digest(target) == item["sha256"]
    return manifest


def bootstrap(seed_diffs):
    by_seed = np.asarray(seed_diffs, dtype=np.float64)
    paired = by_seed.mean(axis=0)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sample = rng.integers(len(paired), size=(RESAMPLES, len(paired)))
    return {
        "seed_deltas": {str(seed): float(values.mean())
                        for seed, values in zip((7, 17), by_seed, strict=True)},
        "mean_delta": float(paired.mean()),
        "interval_95": np.percentile(paired[sample].mean(axis=1), [2.5, 97.5]).tolist(),
        "seed": BOOTSTRAP_SEED, "resamples": RESAMPLES, "units": len(paired),
        "unit": "64 independent source groups",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--main-checkout", type=Path, required=True)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.archive_root.resolve(strict=True)
    e11 = root / "E0011/attempt-01"
    e13 = root / "E0013/attempt-01"
    e15 = args.output.resolve(strict=True)
    m11 = verify_manifest(e11, E0011_MANIFEST_SHA)
    m13 = verify_manifest(e13, E0013_MANIFEST_SHA)
    assert m11["experiment_id"] == "E0011" and m13["experiment_id"] == "E0013"

    historical = args.main_checkout.resolve(strict=True) / "analysis/atom_tables/autoencoder"
    sys.path.insert(0, str(historical))
    from evaluate_decoding import metrics
    baseline_path = Path(__file__).resolve().parents[2] / "baseline/run.py"
    spec = importlib.util.spec_from_file_location("e0015_baseline", baseline_path)
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    audit = Path(__file__).resolve().parents[4]
    folds, cohort = baseline.read_pilot(audit / "experiments/minkowski64-pilot")
    b0000 = root / "B0000/attempt-01/results/cohort.json"
    assert cohort == read_json(b0000)
    targets = folds["validation"]
    assert len(folds["train"]) == 384 and len(targets) == 64
    assert len({row["source_group"] for row in cohort["validation"]}) == 64

    for seed in (7, 17):
        order11 = read_json(e11 / str(seed) / "executed_update_order.json")["candidate"]
        order13 = read_json(e13 / str(seed) / "executed_update_order.json")["control"]
        order15 = read_json(e15 / str(seed) / "executed_update_order.json")["candidate"]
        assert order11 == order13 == order15
        ev11 = read_json(e11 / str(seed) / "candidate/fit-evidence.json")
        ev13 = read_json(e13 / str(seed) / "control/fit-evidence.json")
        ev15 = read_json(e15 / str(seed) / "candidate/fit-evidence.json")
        assert ev13["source_checkpoint_sha256"] == ev15["source_checkpoint_sha256"] == ev11["selected_checkpoint_sha256"]
        assert ev15["optimizer_steps"] == 720
        cp = torch.load(e15 / str(seed) / "candidate/checkpoint.pt", map_location="cpu", weights_only=True)
        assert "second.neighbor_weight" in cp["model"]
        weight = cp["model"]["second.neighbor_weight"]
        assert weight.shape == (16,) and weight.dtype == torch.float32

    arms = {"E0011": (e11, "candidate"), "E0013_control": (e13, "control"),
            "E0015_candidate": (e15, "candidate")}
    scored = {name: {} for name in arms}
    identity = None
    for name, (archive, arm) in arms.items():
        for seed in (7, 17):
            rows = read_json(archive / str(seed) / "per_graph.json")
            ids = [row["sample_id"] for row in rows]
            assert len(ids) == 64 and len(set(ids)) == 64
            if identity is None:
                identity = ids
            assert ids == identity == [row["sample_id"] for row in cohort["validation"]]
            conditions = {"matched": [], "shuffled": []}
            for condition in conditions:
                covers = torch.load(archive / str(seed) / arm / f"{condition}_cover.pt",
                                    map_location="cpu", weights_only=True)
                assert covers.shape == (64, 64, 64) and covers.dtype == torch.bool
                assert baseline.valid_cover(covers).all()
                values = metrics(covers.unsqueeze(1), targets)
                f1 = values["f1"][:, 0].double().tolist()
                recorded = [row[arm][condition]["f1"] for row in rows]
                assert np.allclose(f1, recorded, rtol=0, atol=1e-7)
                conditions[condition] = f1
            scored[name][str(seed)] = conditions

    pairs = {
        "E0015_candidate_minus_E0011": ("E0015_candidate", "matched", "E0011", "matched"),
        "E0015_candidate_minus_E0013_control": ("E0015_candidate", "matched", "E0013_control", "matched"),
        "E0013_control_minus_E0011": ("E0013_control", "matched", "E0011", "matched"),
        "E0015_candidate_matched_minus_shuffled": ("E0015_candidate", "matched", "E0015_candidate", "shuffled"),
        "E0011_matched_minus_shuffled": ("E0011", "matched", "E0011", "shuffled"),
        "E0013_control_matched_minus_shuffled": ("E0013_control", "matched", "E0013_control", "shuffled"),
    }
    paired = {}
    for label, (a, ac, b, bc) in pairs.items():
        seed_diffs = []
        for seed in (7, 17):
            seed_diffs.append(np.asarray(scored[a][str(seed)][ac]) - np.asarray(scored[b][str(seed)][bc]))
        paired[label] = bootstrap(seed_diffs)
    primary = paired["E0015_candidate_minus_E0011"]
    result = {
        "experiment": "E0015 paired reference audit",
        "reference_manifest_sha256": {"E0011": E0011_MANIFEST_SHA, "E0013": E0013_MANIFEST_SHA},
        "checks": {"all_reference_artifacts_manifest_verified": True,
                   "E0011_E0013_E0015_update_orders_identical": True,
                   "E0013_and_E0015_start_from_E0011_selected_state": True,
                   "same_ordered_64_development_targets": True,
                   "384_train_64_dev_only": True,
                   "covers_valid_and_replayed_from_saved_files": True},
        "seed_mean_f1": {arm: {seed: {cond: float(np.mean(vals[cond])) for cond in ("matched", "shuffled")}
                                for seed, vals in seeds.items()} for arm, seeds in scored.items()},
        "paired": paired,
        "qualifies_vs_E0011": (primary["mean_delta"] >= 0.005
                               and min(primary["seed_deltas"].values()) > 0
                               and primary["interval_95"][0] > 0),
    }
    path = e15 / "paired-reference-audit.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
