"""Re-score the sealed E0011, E0013 control, and E0014 development covers."""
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
E0014_MANIFEST_SHA = "42936263a69126bf9b05fc19d98c5bbb715366b85d70992cc073bb6d42082e12"
E0014_START = {7: "8e4849e2031d4cfc10a4fa30c35ee7c3a0210ac8017caf4512ddc506cc3561a5",
              17: "45a41fd0838fa78f1406771966c4afb301f929fd94fd3c5457c4d2c9e2e91119"}
E0013_CONTROL = {7: "d9b684dc061c93b5a272ac649cdbfcb7715eaeb6b3baaa432846c74a3bda7f7c",
                 17: "42e5a68841b0d5a6cbdc0f1eaff34d9e46277ff042c4d230ae5b072d603b8a4d"}
BOOTSTRAP_SEED = 20261202
RESAMPLES = 10_000


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def verify_manifest(root, expected_sha):
    path = root / "artifact-manifest.json"
    assert digest(path) == expected_sha, (path, digest(path))
    manifest = read_json(path)
    files = {item["path"]: item for item in manifest["artifacts"]}
    for rel, item in files.items():
        target = root / rel
        assert target.stat().st_size == item["size_bytes"], target
        assert digest(target) == item["sha256"], target
    return manifest, files


def bootstrap(seed_diffs):
    by_seed = np.asarray(seed_diffs, dtype=np.float64)
    paired = by_seed.mean(axis=0)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sample = rng.integers(len(paired), size=(RESAMPLES, len(paired)))
    return {"seed_deltas": {str(seed): float(values.mean())
                             for seed, values in zip((7, 17), by_seed, strict=True)},
            "mean_delta": float(paired.mean()),
            "interval_95": np.percentile(paired[sample].mean(axis=1), [2.5, 97.5]).tolist(),
            "seed": BOOTSTRAP_SEED, "resamples": RESAMPLES, "units": len(paired),
            "unit": "independent source_group; 64 unique source groups"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--main-checkout", type=Path, required=True)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.archive_root.resolve(strict=True)
    e11 = root / "E0011/attempt-01"
    e13 = root / "E0013/attempt-01"
    e14 = root / "E0014/attempt-01"
    m11, f11 = verify_manifest(e11, E0011_MANIFEST_SHA)
    m13, f13 = verify_manifest(e13, E0013_MANIFEST_SHA)
    m14, f14 = verify_manifest(e14, E0014_MANIFEST_SHA)
    assert m11["experiment_id"] == "E0011" and m13["experiment_id"] == "E0013"
    assert m14["experiment_id"] == "E0014"

    main_checkout = args.main_checkout.resolve(strict=True)
    historical = main_checkout / "analysis/atom_tables/autoencoder"
    sys.path.insert(0, str(historical))
    from evaluate_decoding import metrics
    baseline_path = Path(__file__).resolve().parents[2] / "baseline/run.py"
    spec = importlib.util.spec_from_file_location("e0014_baseline", baseline_path)
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    audit = Path(__file__).resolve().parents[4]
    folds, cohort = baseline.read_pilot(audit / "experiments/minkowski64-pilot")
    assert len(folds["train"]) == 384 and len(folds["validation"]) == 64
    assert cohort == read_json(root / "B0000/attempt-01/results/cohort.json")
    targets = folds["validation"]
    assert len({x["source_group"] for x in cohort["validation"]}) == 64

    # Verify the exact cloned source state and all three equal-update orders.
    provenance14 = read_json(e14 / "provenance.json")
    for seed in (7, 17):
        rel = f"{seed}/candidate/checkpoint.pt"
        assert f11[rel]["sha256"] == E0014_START[seed]
        start = torch.load(e11 / rel, map_location="cpu", weights_only=True)
        snapshot = torch.load(e14 / str(seed) / "source_snapshot.pt", map_location="cpu", weights_only=True)
        assert snapshot["epoch"] == start["epoch"]
        assert snapshot["validation_nll"] == start["validation_nll"]
        assert set(snapshot["model"]) == set(start["model"])
        assert all(torch.equal(snapshot["model"][k], start["model"][k]) for k in start["model"])
        assert provenance14["inputs"][str(seed)]["source_checkpoint_sha256"] == E0014_START[seed]

        order11 = read_json(e11 / str(seed) / "executed_update_order.json")["candidate"]
        order13 = read_json(e13 / str(seed) / "executed_update_order.json")
        order14 = read_json(e14 / str(seed) / "executed_update_order.json")["candidate"]
        assert order13["control"] == order11 == order14
        evidence13 = read_json(e13 / str(seed) / "control/fit-evidence.json")
        evidence14 = read_json(e14 / str(seed) / "candidate/fit-evidence.json")
        assert evidence13["source_checkpoint_sha256"] == E0014_START[seed]
        assert evidence13["selected_checkpoint_sha256"] == E0013_CONTROL[seed]
        assert evidence13["optimizer_steps"] == evidence14["optimizer_steps"] == 720
        assert evidence14["optimizer_learning_rate"] == 0.0005
        assert evidence14["source_checkpoint_sha256"] == E0014_START[seed]
        assert read_json(e13 / "summary.json")["seeds"][str(seed)]["arms"]["control"]["threshold"] == ({7: 0.51, 17: 0.53}[seed])

    # Re-score saved matched and donor-rotated covers against the same ordered dev truth.
    arm_for = {"E0011": (e11, "candidate"), "E0013_control": (e13, "control"),
               "E0014_candidate": (e14, "candidate")}
    scored = {name: {} for name in arm_for}
    identity = None
    for name, (archive, arm) in arm_for.items():
        for seed in (7, 17):
            rows = read_json(archive / str(seed) / "per_graph.json")
            ids = [row["sample_id"] for row in rows]
            assert len(ids) == 64 and len(set(ids)) == 64
            if identity is None:
                identity = ids
            assert ids == identity
            metric_rows = {"matched": [], "shuffled": []}
            for condition in ("matched", "shuffled"):
                covers = torch.load(archive / str(seed) / arm / f"{condition}_cover.pt",
                                    map_location="cpu", weights_only=True)
                assert covers.shape == (64, 64, 64) and covers.dtype == torch.bool
                values = metrics(covers.unsqueeze(1), targets)
                f1 = values["f1"][:, 0].double().tolist()
                metric_rows[condition] = f1
                recorded = [row[arm][condition]["f1"] for row in rows]
                assert np.allclose(f1, recorded, rtol=0, atol=1e-7)
            scored[name][str(seed)] = metric_rows
    assert identity == [row["sample_id"] for row in cohort["validation"]]

    contrasts = {
        "E0014_candidate_minus_E0011": ("E0014_candidate", "matched", "E0011", "matched"),
        "E0014_candidate_minus_E0013_control": ("E0014_candidate", "matched", "E0013_control", "matched"),
        "E0013_control_minus_E0011": ("E0013_control", "matched", "E0011", "matched"),
        "E0014_candidate_matched_minus_shuffled": ("E0014_candidate", "matched", "E0014_candidate", "shuffled"),
    }
    paired = {}
    for key, (a, ac, b, bc) in contrasts.items():
        seed_diffs = []
        for seed in (7, 17):
            av = np.asarray(scored[a][str(seed)][ac])
            bv = np.asarray(scored[b][str(seed)][bc])
            assert av.shape == bv.shape == (64,)
            seed_diffs.append(av - bv)
        paired[key] = bootstrap(seed_diffs)

    result = {
        "experiment": "E0014 reference audit",
        "archive_manifest_sha256": {"E0011": E0011_MANIFEST_SHA,
                                     "E0013": E0013_MANIFEST_SHA,
                                     "E0014": E0014_MANIFEST_SHA},
        "reference_checks": {
            "E0011_initial_state_full_tensor_exact": True,
            "E0013_control_start_checkpoint_is_E0011_checkpoint": True,
            "E0013_control_and_E0014_candidate_update_order_equal_E0011": True,
            "E0013_controls_replayed_from_manifest_verified_covers": True,
            "same_ordered_64_development_targets": True,
            "only_384_train_and_64_development_payloads_read": True,
        },
        "replayed_seed_mean_f1": {
            arm: {seed: {condition: float(np.mean(values[condition]))
                         for condition in ("matched", "shuffled")}
                  for seed, values in seeds.items()}
            for arm, seeds in scored.items()},
        "paired": paired,
        "qualifies_vs_E0011": (paired["E0014_candidate_minus_E0011"]["mean_delta"] >= 0.005
                               and min(paired["E0014_candidate_minus_E0011"]["seed_deltas"].values()) > 0
                               and paired["E0014_candidate_minus_E0011"]["interval_95"][0] > 0),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
