"""Compare a birth-dependent cutoff with E0009's scalar cutoff."""

import argparse
import hashlib
import importlib.util
import json
import platform
import sys
import time
from pathlib import Path
from statistics import median

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parents[3]
MAIN = Path("/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav")
DECODER_SHA = "6a7163ac8a67addab4b3be40f216f6402eb65a4dfb4fd8f7f0603b6be4f10abf"
PLAN_SHA = "d2df82b0f046567ccd93f89bf1b258443d494175ff89970f871035f87316701c"
BASELINE_SHA = "441ad04bfb6b9162b64876d52d3039d38bdbc703e5493f478f63fb914b614e2a"
E0009_SHA = "fec33d7d383ba7270a906c9c1287451195ef2e702d437a9ce5190830a83713e6"
E0009_MANIFEST_SHA = "fa56388c061b0353fe12c695be7a0af85bcb6ad3fc3071c20a4f4fae5fcb42ef"
B0000_MANIFEST_SHA = "542ab36f524cd1fb6c9e522b903159f08bf0e2a17653dee626ea502f4cc7d036"
SPLIT_SHA = "6086f256266f92282f5d50e0fd09082d5052a8f0f15f2cd5f88d84bac9e64cc5"
CHECKPOINTS = {
    7: "9cbfb1d489011fbfd9ebf398c17acbf2d73ae6b57dd3a0e445b69ab7cb27c563",
    17: "5058031fa169e4522623a92203665dbc4724c028a97a791fa3d41299a72a8f20",
}
REPLAY = {7: 0.8258447833359241, 17: 0.8198674004524946}
GRID = tuple(i / 100 for i in range(1, 100))
BOOTSTRAP_SEED = 20261202
RESAMPLES = 10_000


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def locked_module(name, path, sha):
    assert digest(path) == sha, (str(path), digest(path), sha)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def locked_archive(root, sha):
    manifest_path = root / "artifact-manifest.json"
    assert digest(manifest_path) == sha
    manifest = json.loads(manifest_path.read_bytes())
    entries = {item["path"]: item for item in manifest["artifacts"]}

    def verify(relative):
        path = root / relative
        item = entries[relative]
        assert path.stat().st_size == item["size_bytes"]
        assert digest(path) == item["sha256"]
        return path, item["sha256"]

    return manifest, verify


def cutoff_tensor(q, slope=0.20, atoms=64):
    """Return [1,parent,child] cutoffs with the schedule on the child axis."""
    child = torch.arange(atoms, dtype=torch.float32)
    by_child = (torch.as_tensor(q, dtype=torch.float32) + slope * (child / (atoms - 1) - 0.5))
    by_child = by_child.clamp(0.01, 0.99)
    return by_child.view(1, 1, atoms).expand(1, atoms, atoms).contiguous()


def check_cutoff_and_rollout(rollout):
    # Axis, clipping and zero-slope invariants.
    scheduled = cutoff_tensor(0.53)
    assert scheduled.shape == (1, 64, 64)
    assert torch.equal(scheduled[0], scheduled[0, :1].expand(64, 64))
    for t in range(64):
        expected = min(0.99, max(0.01, 0.53 + 0.20 * (t / 63 - 0.5)))
        assert torch.allclose(scheduled[0, :, t], torch.full((64,), expected), atol=1e-7, rtol=0)
    assert cutoff_tensor(0.53, slope=0.0).eq(0.53).all()
    low, high = cutoff_tensor(0.01), cutoff_tensor(0.99)
    assert torch.isclose(low.min(), torch.tensor(0.01))
    assert torch.isclose(high.max(), torch.tensor(0.99))
    assert torch.isclose(low[0, 0, 1], torch.tensor(0.01))
    assert torch.isclose(high[0, 0, 62], torch.tensor(0.99))

    # A zero-logit synthetic model gives p=0.5. Strict > rejects equality.
    from types import SimpleNamespace
    model = SimpleNamespace(
        latent=torch.zeros(1),
        base=SimpleNamespace(parent_logit_mlp=lambda x: torch.zeros((*x.shape[:-1], 1))),
        parent_inputs=lambda previous, _child: previous,
        next_state=lambda parents, previous: previous[:, 0],
    )
    residual = torch.zeros((1, 64, 64))
    equality = rollout(model, residual, torch.full((1, 64, 64), 0.5))
    assert not equality.any()
    above = rollout(model, residual, torch.full((1, 64, 64), 0.49))
    assert above[0, 0, 1]


def candidate_cutoff(q):
    return cutoff_tensor(q)


def score_cover(metrics, prediction, target):
    return metrics(prediction.unsqueeze(1), target)


def policy_predict(rollout, model, residual, policy, q):
    acceptance = q if policy == "control" else candidate_cutoff(q)
    return rollout(model, residual, acceptance)


def summarise_metrics(metric_rows):
    return {
        "precision": metric_rows["precision"].double().mean().item(),
        "recall": metric_rows["recall"].double().mean().item(),
        "f1": metric_rows["f1"].double().mean().item(),
        "exact_ordered_matches": int(metric_rows["exact"].sum().item()),
        "rollouts": int(metric_rows["exact"].numel()),
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-checkout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve(strict=True)
    main_checkout = args.main_checkout.resolve(strict=True)
    historical = main_checkout / "analysis/atom_tables/autoencoder"
    sys.path.insert(0, str(AUDIT / "QuantumGravPy/src"))
    sys.path.insert(0, str(historical))
    from evaluate_decoding import metrics, pack, rollout
    from test_parent_scorer import NonlinearScorer
    from train import AtomAutoencoder, get_loader, initialize, prepare
    import QuantumGrav.models.autoregressive_decoder as decoder

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert digest(Path(decoder.__file__)) == DECODER_SHA
    baseline = locked_module("baseline_e0010", AUDIT / "experiments/autoencoder-program/baseline/run.py", BASELINE_SHA)
    e0009 = locked_module("e0009_e0010", HERE.parent / "E0009/run_experiment.py", E0009_SHA)
    e0004 = locked_module("e0004_e0010", HERE.parent / "E0004/run_experiment.py",
                          "92412970b036e952477536427799ee6d360390f210662ab51da75ba55976215e")
    assert digest(HERE / "plan.md") == PLAN_SHA
    assert digest(AUDIT / "experiments/autoencoder-program/baseline/run.py") == BASELINE_SHA
    assert baseline.SPLIT_SHA == SPLIT_SHA
    check_cutoff_and_rollout(rollout)

    archive_root = output.parents[1]
    _, verify_e0009 = locked_archive(archive_root / "E0009/attempt-01", E0009_MANIFEST_SHA)
    e0009_manifest, _ = locked_archive(archive_root / "E0009/attempt-01", E0009_MANIFEST_SHA)
    b0000_manifest, verify_b0000 = locked_archive(archive_root / "B0000/attempt-01", B0000_MANIFEST_SHA)
    b0000_provenance_path, b0000_provenance_sha = verify_b0000("results/manifest.json")
    b0000_provenance = json.loads(b0000_provenance_path.read_bytes())
    assert digest(AUDIT / "experiments/autoencoder-program/baseline/results/manifest.json") == b0000_provenance_sha
    historical_sha = b0000_provenance["historical_source_sha256"]
    assert historical_sha
    assert all(digest(main_checkout / relative) == sha for relative, sha in historical_sha.items())

    pilot = AUDIT / "experiments/minkowski64-pilot"
    folds, cohort = baseline.read_pilot(pilot)
    cohort_path, cohort_sha = verify_b0000("results/cohort.json")
    assert cohort == json.loads(cohort_path.read_bytes())
    assert {name: len(rows) for name, rows in folds.items()} == {"train": 384, "validation": 64}
    prepared = {name: prepare(cover) for name, cover in folds.items()}
    dev = prepared["validation"]
    target = dev[-2]
    recipients = torch.arange(len(target))
    donors = recipients.roll(1)
    assert (recipients != donors).all() and len(torch.unique(donors)) == len(donors)
    altered_target = target[donors]
    assert not torch.equal(target, altered_target)
    write(output / "cohort.json", cohort)

    summary = {
        "experiment": "E0010", "seeds": {}, "optimizer_steps": 0,
        "policies": ["control", "candidate"], "threshold_grid": list(GRID),
        "threshold_selection": "maximum mean per-graph free ordered cover-link F1; lowest q on exact tie",
        "schedule": "clamp(q + 0.20*(child/63 - 0.5), 0.01, 0.99), float32, child axis; strict probability > cutoff",
        "cohort": {"train": 384, "development": 64, "scored_fold": "development",
                   "code_shape": [64, 16], "code_dtype": "float32"},
        "checks": {"synthetic_cutoff_axis_clipping_zero_slope_strict_threshold": True,
                   "target_and_ids_absent_from_free_inference": True},
        "paired": {},
    }
    contrasts = {name: [] for name in (
        "candidate_minus_control_matched", "control_matched_minus_shuffled",
        "candidate_matched_minus_shuffled")}
    started = time.perf_counter()
    scorer = e0004.birth_gap_scorer(NonlinearScorer)

    for seed, checkpoint_sha in CHECKPOINTS.items():
        torch.manual_seed(seed)
        checkpoint_path, actual_sha = verify_e0009(f"{seed}/candidate/checkpoint.pt")
        assert actual_sha == checkpoint_sha
        yaml_path, yaml_sha = verify_b0000(f"results/{seed}/decoder.yaml")
        historical_yaml = historical / "results" / str(seed) / "decoder.yaml"
        assert yaml_sha == digest(historical_yaml)
        assert yaml_sha == e0009_manifest["input_provenance"]["inputs"][str(seed)]["decoder_yaml_sha256"]
        config = yaml.load(yaml_path.read_text(), Loader=get_loader())["decoder"]
        assert config["parent_birth_position"] and config["parent_step_context"]
        base, latent, _ = initialize(config, seed, baseline.ATOMS)
        model = e0009.install_neighbor_residual(scorer(AtomAutoencoder(base, latent, 48, birth_only=False)))
        checkpoint = torch.load(checkpoint_path, weights_only=True, map_location="cpu")
        model.load_state_dict(checkpoint["model"], strict=True)
        model.eval().requires_grad_(False)
        codes = model.encode(*dev[:3])
        assert codes.shape == (64, 64, 16) and codes.dtype == torch.float32
        residual = model.residual(codes)
        assert residual.shape == (64, 64, 64)
        # A constant tensor acceptance must reproduce scalar rollout bit-for-bit.
        constant = torch.full((1, 64, 64), 0.53, dtype=torch.float32)
        scalar_replay = rollout(model, residual, 0.53)
        tensor_replay = rollout(model, residual, constant)
        assert torch.equal(scalar_replay, tensor_replay)
        replay_f1 = pack(metrics(scalar_replay.unsqueeze(1), target))["f1"]
        assert abs(replay_f1 - REPLAY[seed]) <= 1e-6, (seed, replay_f1, REPLAY[seed])

        seed_dir = output / str(seed)
        seed_dir.mkdir()
        seed_summary = {"checkpoint_sha256": checkpoint_sha, "checkpoint_epoch": checkpoint["epoch"],
                        "code_shape": list(codes.shape), "code_dtype": str(codes.dtype),
                        "constant_tensor_scalar_replay_exact": True,
                        "q_0_53_scalar_control_f1": replay_f1, "policies": {}}
        selected_predictions = {}
        per_graph = [{"sample_id": row["sample_id"], "source_group": row["source_group"]}
                     for row in cohort["validation"]]
        for policy in ("control", "candidate"):
            sweep = []
            for q in GRID:
                prediction = policy_predict(rollout, model, residual, policy, q)
                sweep.append({"q": q, **summarise_metrics(metrics(prediction.unsqueeze(1), target))})
            best_f1 = max(row["f1"] for row in sweep)
            chosen = next(row for row in sweep if row["f1"] == best_f1)
            q = chosen["q"]
            write(seed_dir / f"{policy}_threshold_sweep.json", {"rows": sweep, "selected_q": q})
            acceptance = q if policy == "control" else candidate_cutoff(q)
            prediction = rollout(model, residual, acceptance)
            selected_predictions[policy] = prediction
            altered_prediction = rollout(model, residual, acceptance)
            assert torch.equal(prediction, altered_prediction)
            assert not torch.equal(metrics(prediction.unsqueeze(1), target)["f1"],
                                   metrics(altered_prediction.unsqueeze(1), altered_target)["f1"])
            valid_matched = baseline.valid_cover(prediction)
            assert valid_matched.all()
            shuffled_codes = codes[donors]
            shuffled_residual = model.residual(shuffled_codes)
            shuffled_prediction = rollout(model, shuffled_residual, acceptance)
            valid_shuffled = baseline.valid_cover(shuffled_prediction)
            assert valid_shuffled.all()
            shuffled_again = rollout(model, shuffled_residual, acceptance)
            assert torch.equal(shuffled_prediction, shuffled_again)
            nll = model.nll(residual, *dev[-2:])
            assert nll.shape == (64,) and torch.isfinite(nll).all()
            matched_metrics = metrics(prediction.unsqueeze(1), target)
            shuffled_metrics = metrics(shuffled_prediction.unsqueeze(1), target)
            for i, row in enumerate(per_graph):
                row[policy] = {
                    "matched": {key: values[i, 0].item() for key, values in matched_metrics.items()},
                    "shuffled": {key: values[i, 0].item() for key, values in shuffled_metrics.items()},
                    "teacher_forced_link_nll": nll[i].item(),
                    "matched_valid": bool(valid_matched[i]), "shuffled_valid": bool(valid_shuffled[i]),
                }
            torch.save(prediction, seed_dir / f"{policy}_matched_cover.pt")
            torch.save(shuffled_prediction, seed_dir / f"{policy}_shuffled_cover.pt")

            def infer():
                return rollout(model, model.residual(model.encode(*dev[:3])), acceptance)

            infer()
            timings = []
            for _ in range(5):
                start = time.perf_counter()
                infer()
                timings.append(time.perf_counter() - start)
            seed_summary["policies"][policy] = {
                "selected_q": q, "matched": pack(matched_metrics), "shuffled": pack(shuffled_metrics),
                "teacher_forced_link_nll_mean": nll.double().mean().item(),
                "valid_matched": int(valid_matched.sum()), "valid_shuffled": int(valid_shuffled.sum()),
                "target_perturbation_predictions_exact": True,
                "warmed_64_graph_rollout_seconds": timings,
                "median_warmed_64_graph_rollout_seconds": median(timings),
            }
        assert torch.equal(selected_predictions["control"], rollout(model, residual,
                                                                      seed_summary["policies"]["control"]["selected_q"]))
        assert torch.equal(selected_predictions["candidate"], rollout(model, residual,
            candidate_cutoff(seed_summary["policies"]["candidate"]["selected_q"])))
        deltas = {
            "candidate_minus_control_matched": [r["candidate"]["matched"]["f1"] - r["control"]["matched"]["f1"] for r in per_graph],
            "control_matched_minus_shuffled": [r["control"]["matched"]["f1"] - r["control"]["shuffled"]["f1"] for r in per_graph],
            "candidate_matched_minus_shuffled": [r["candidate"]["matched"]["f1"] - r["candidate"]["shuffled"]["f1"] for r in per_graph],
        }
        for name, values in deltas.items():
            contrasts[name].append(values)
        write(seed_dir / "per_graph_metrics.json", per_graph)
        seed_summary["target_perturbation_test"] = "identical covers for fixed codes and acceptance; scoring targets replaced separately"
        summary["seeds"][str(seed)] = seed_summary
        write(output / "summary.json", summary)

    summary["paired"] = {name: baseline.bootstrap(values) for name, values in contrasts.items()}
    primary = summary["paired"]["candidate_minus_control_matched"]
    summary["qualifies"] = (primary["mean_delta"] >= 0.005 and min(primary["seed_deltas"].values()) > 0
                            and primary["interval_95"][0] > 0)
    summary["evaluation_seconds"] = time.perf_counter() - started
    assert summary["evaluation_seconds"] < 30 * 60
    write(output / "summary.json", summary)


if __name__ == "__main__":
    main()
