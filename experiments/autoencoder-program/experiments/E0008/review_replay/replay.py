"""Replay the locked E0008 candidate covers from sealed checkpoints."""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import platform
import sys
import time
from pathlib import Path

import torch
import yaml

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parents[4]
MAIN = Path("/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav")
OUTPUT = Path("/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0008/attempt-03")
ATTEMPT02_SHA = "3ce4519487f83cd73843e9804267e213aea4502477837fe4eb7af88e365c6236"
E8_RUNNER_SHA = "31c5d06238441e5a457d0b5f162bee95e10b4ac55073fd14a97ba2e310034324"
LOCKED = {
    7: {"checkpoint": "d0d88b15d3d24c94b3018522bc2170a2a7941f8fc0c5105ffc9d5bb422717ece", "threshold": 0.53},
    17: {"checkpoint": "b224e5fe0b39b9a8adfa45a98f9cd487ce33e40f9a1b8d0ff34021c8629cc4cb", "threshold": 0.54},
}
RECONSTRUCTION = {
    "expected_pre_resume_runner_sha256": "affc92a9c0ba787591ffc528346bd0dc4e728eb4458547cb111aa047b08755e2",
    "recovered": False,
    "evidence": "Original tool-session JSONL was searched; the add/update patch sequence was replayed in memory and reversed-diff candidates were checked, but no reconstruction matched the expected SHA. No runner bytes were written or guessed.",
    "attempted_reconstruction_sha256": [
        "e566fddc103d18cff97beb535dda040c5726d97c7ac205d92cd166550cdaae03",
        "5bf096b45eb00aa474ac75b04d0603f3ccf33e65a00c3142b666df10554010f7",
        "550b689a6b8e57eb7feaf027a6739aabb3ad1d2be8e087fdf54fc648beadf4d0",
    ],
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_archive(root, expected_sha):
    manifest_path = root / "artifact-manifest.json"
    assert digest(manifest_path) == expected_sha
    manifest = read(manifest_path)
    failures = []
    for item in manifest["artifacts"]:
        path = root / item["path"]
        if path.stat().st_size != item["size_bytes"] or digest(path) != item["sha256"]:
            failures.append(item["path"])
    assert not failures, failures
    return manifest


def compare_scalar(observed, expected, tolerance=1e-6):
    return abs(float(observed) - float(expected)) <= tolerance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-checkout", type=Path, default=MAIN)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve(strict=True)
    assert output == OUTPUT and output.name == "attempt-03"
    attempt02 = output.parent / "attempt-02"
    manifest02 = verify_archive(attempt02, ATTEMPT02_SHA)
    provenance02 = read(attempt02 / "provenance.json")
    summary02 = read(attempt02 / "summary.json")
    assert digest(AUDIT / "experiments/autoencoder-program/experiments/E0008/run_experiment.py") == E8_RUNNER_SHA

    e8_runner = load_module("e0008_attempt02_runner", AUDIT / "experiments/autoencoder-program/experiments/E0008/run_experiment.py")
    e0006 = e8_runner.load_e0006()
    e0004 = e0006.load_e0004()
    e0003 = e0004.load_e0003()
    baseline = e0003.load_baseline()
    historical = args.main_checkout / "analysis/atom_tables/autoencoder"
    sys.path.insert(0, str(historical))
    from evaluate_decoding import metrics, pack, rollout
    from test_parent_scorer import NonlinearScorer
    from train import AtomAutoencoder, get_loader, initialize, prepare, verify_nll
    import QuantumGrav.models.autoregressive_decoder as decoder

    assert digest(Path(decoder.__file__)) == baseline.DECODER_SHA
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)

    b0000 = output.parent.parent / "B0000/attempt-01"
    bmanifest = verify_archive(b0000, e0003.ARCHIVE_SHA)
    bfiles = {item["path"]: item for item in bmanifest["artifacts"]}

    def verify_b0000(path):
        item = bfiles[str(path.relative_to(b0000))]
        assert path.stat().st_size == item["size_bytes"]
        assert digest(path) == item["sha256"]
        return item["sha256"]

    cohort_sha = verify_b0000(b0000 / "results/cohort.json")
    assert cohort_sha == provenance02["B0000_cohort_sha256"]
    bprovenance = read(b0000 / "results/manifest.json")
    verify_b0000(b0000 / "results/manifest.json")
    assert baseline.module_digests(args.main_checkout, Path("analysis")) == bprovenance["historical_source_sha256"]
    assert baseline.SPLIT_SHA == provenance02["split_sha256"]
    assert e0003.BASELINE_SHA == "441ad04bfb6b9162b64876d52d3039d38bdbc703e5493f478f63fb914b614e2a"

    pilot = AUDIT / "experiments/minkowski64-pilot"
    folds, cohort = baseline.read_pilot(pilot)
    assert set(folds) == {"train", "validation"}
    assert len(folds["train"]) == 384 and len(folds["validation"]) == 64
    assert cohort == read(b0000 / "results/cohort.json") == read(attempt02 / "cohort.json")
    prepared = {fold: prepare(cover) for fold, cover in folds.items()}
    dev = prepared["validation"]
    target = dev[-2]
    donors = torch.arange(len(target)).roll(1)
    assert len(donors.unique()) == 64 and (donors != torch.arange(64)).all()
    swapped_target = target[donors]
    assert not torch.equal(target, swapped_target)

    e6_root = output.parent.parent / "E0006/attempt-01"
    e6_files = {item["path"]: item for item in read(e6_root / "artifact-manifest.json")["artifacts"]}
    Candidate = e0004.birth_gap_scorer(NonlinearScorer)
    recovered_candidate_rows = []
    result = {"attempt_02_manifest_sha256": ATTEMPT02_SHA, "seeds": {}, "source_recovery": RECONSTRUCTION}
    started = time.perf_counter()

    for seed, lock in LOCKED.items():
        seed02 = attempt02 / str(seed)
        reference_rows = read(seed02 / "per_graph.json")
        assert len(reference_rows) == 64
        assert [row["sample_id"] for row in reference_rows] == [row["sample_id"] for row in cohort["validation"]]
        checkpoint_path = seed02 / "candidate/checkpoint.pt"
        expected_checkpoint = lock["checkpoint"]
        manifest_item = next(x for x in manifest02["artifacts"] if x["path"] == f"{seed}/candidate/checkpoint.pt")
        assert manifest_item["sha256"] == expected_checkpoint
        assert checkpoint_path.stat().st_size == manifest_item["size_bytes"]
        assert digest(checkpoint_path) == expected_checkpoint
        input_entry = provenance02["inputs"][str(seed)]
        # E0008 provenance records the E0006 input checkpoint here; the selected
        # E0008 candidate checkpoint is independently locked above.
        e6_checkpoint = e6_files[f"{seed}/candidate/checkpoint.pt"]
        assert input_entry["source_checkpoint_sha256"] == e6_checkpoint["sha256"]
        config_path = b0000 / f"results/{seed}/decoder.yaml"
        config_sha = verify_b0000(config_path)
        assert config_sha == input_entry["decoder_yaml_sha256"]
        original_yaml = historical / "results" / str(seed) / "decoder.yaml"
        assert digest(original_yaml) == config_sha

        parsed = yaml.load(config_path.read_text(), Loader=get_loader())["decoder"]
        assert parsed["parent_birth_position"] and parsed["parent_step_context"]
        torch.manual_seed(seed)
        base, latent, _ = initialize(parsed, seed, baseline.ATOMS)
        model = Candidate(AtomAutoencoder(base, latent, 48, birth_only=False)).eval()
        state = torch.load(checkpoint_path, weights_only=True, map_location="cpu")["model"]
        model.load_state_dict(state, strict=True)
        model.requires_grad_(False)
        codes = e0003.encode(model, dev)
        assert codes.shape == (64, 64, 16) and codes.dtype == torch.float32
        threshold = lock["threshold"]

        def score_targets(code_array, scoring_target):
            prediction = rollout(model, model.residual(code_array), threshold)
            return prediction, metrics(prediction.unsqueeze(1), scoring_target)

        conditions = {}
        per_seed_rows = []
        max_score_diff = {"f1": 0.0, "precision": 0.0, "recall": 0.0}
        max_nll_diff = 0.0
        discrete_matches = True
        for condition, condition_codes in (("matched", codes), ("shuffled", codes[donors])):
            prediction, scores = score_targets(condition_codes, target)
            swapped_prediction, swapped_scores = score_targets(condition_codes, swapped_target)
            assert torch.equal(prediction, swapped_prediction)
            assert not torch.equal(scores["f1"], swapped_scores["f1"])
            valid = baseline.valid_cover(prediction)
            assert valid.all()
            nll = model.nll(model.residual(condition_codes), dev[-2], dev[-1])
            summary_condition = summary02["seeds"][str(seed)]["arms"]["candidate"]["conditions"][condition]
            assert int(valid.sum()) == summary_condition["valid_ordered_covers"] == 64
            measured = pack(scores)
            for key in ("f1", "precision", "recall"):
                assert compare_scalar(measured[key], summary_condition[key], 1e-6)
            assert int(measured["exact_ordered_matches"]) == int(summary_condition["exact_ordered_matches"])
            nll_tolerance = float(summary02["seeds"][str(seed)]["arms"]["candidate"].get(
                "selected_validation_cache_tolerance", 1e-6))
            assert compare_scalar(nll.double().mean().item(),
                                  summary_condition["mean_teacher_forced_link_nll"], nll_tolerance)
            conditions[condition] = {**measured, "mean_teacher_forced_link_nll": nll.double().mean().item(),
                                     "valid_ordered_covers": int(valid.sum()),
                                     "target_swap_predictions_exact": True}
            torch.save(prediction, output / str(seed) / "candidate" / f"{condition}_cover.pt")
            saved = torch.load(output / str(seed) / "candidate" / f"{condition}_cover.pt",
                               weights_only=True, map_location="cpu")
            assert torch.equal(saved, prediction)
            for i, original_row in enumerate(reference_rows):
                assert original_row["sample_id"] == cohort["validation"][i]["sample_id"]
                original_metrics = original_row["candidate"][condition]
                row = {"sample_id": original_row["sample_id"], "condition": condition,
                       "f1": float(scores["f1"][i, 0]), "precision": float(scores["precision"][i, 0]),
                       "recall": float(scores["recall"][i, 0]), "exact": bool(scores["exact"][i, 0]),
                       "valid_ordered_cover": bool(valid[i]),
                       "teacher_forced_link_nll": float(nll[i])}
                for key in ("f1", "precision", "recall"):
                    diff = abs(row[key] - float(original_metrics[key]))
                    max_score_diff[key] = max(max_score_diff[key], diff)
                    assert diff <= 1e-6, (seed, original_row["sample_id"], condition, key, diff)
                for key in ("exact", "valid_ordered_cover"):
                    original_value = (bool(original_metrics["exact"]) if key == "exact"
                                      else bool(original_metrics["valid_ordered_cover"]))
                    assert row[key] == original_value, (seed, original_row["sample_id"], condition, key)
                nll_diff = abs(row["teacher_forced_link_nll"] - float(original_metrics["teacher_forced_link_nll"]))
                max_nll_diff = max(max_nll_diff, nll_diff)
                assert nll_diff <= nll_tolerance, (seed, original_row["sample_id"], condition, "nll", nll_diff, nll_tolerance)
                per_seed_rows.append(row)

        matched_f1 = sum(r["f1"] for r in per_seed_rows if r["condition"] == "matched") / 64
        reference_f1 = summary02["seeds"][str(seed)]["arms"]["candidate"]["conditions"]["matched"]["f1"]
        assert compare_scalar(matched_f1, reference_f1, 1e-6)
        assert len(per_seed_rows) == 128
        result["seeds"][str(seed)] = {
            "threshold": threshold, "checkpoint_sha256": expected_checkpoint,
            "matched_mean_f1": matched_f1, "attempt02_matched_mean_f1": reference_f1,
            "conditions": conditions, "max_per_graph_metric_abs_diff": max_score_diff,
            "max_per_graph_teacher_forced_nll_abs_diff": max_nll_diff,
            "logged_nll_tolerance": nll_tolerance,
            "recipient_ids_exact": True, "discrete_rows_exact": discrete_matches,
            "target_swap_predictions_exact": True, "valid_covers": True,
            "per_graph_rows": per_seed_rows,
        }
        recovered_candidate_rows.extend({"seed": seed, **row} for row in per_seed_rows)

    result["evaluation_seconds"] = time.perf_counter() - started
    result["source"] = {
        "attempt02_manifest_sha256": ATTEMPT02_SHA,
        "attempt02_provenance_sha256": digest(attempt02 / "provenance.json"),
        "attempt02_original_runner_sha256": provenance02["attempt_02_source_sha256"]["run_experiment.py"],
        "published_runner_sha256": E8_RUNNER_SHA,
        "review_replay_runner_sha256": digest(HERE / "replay.py"),
        "review_replay_plan_sha256": digest(HERE.parent / "review-replay.md"),
        "b0000_manifest_sha256": e0003.ARCHIVE_SHA,
        "historical_source_sha256": baseline.module_digests(args.main_checkout, Path("analysis")),
        "audit_decoder_sha256": baseline.DECODER_SHA,
        "python": sys.version, "python_executable": sys.executable,
        "platform": platform.platform(), "threads": 1,
        "packages": {name: importlib.metadata.version(name) for name in
                     ("torch", "torch-geometric", "numpy", "PyYAML", "zarr", "jsonschema")},
        "folds_loaded": {"train": 384, "validation": 64}, "evaluated_fold": "validation only",
        "pilot_test_or_confirmation_access": False,
    }
    baseline.write(output / "cohort.json", cohort)
    baseline.write(output / "per_graph_replay.json", recovered_candidate_rows)
    baseline.write(output / "summary.json", result)
    print(json.dumps({"seeds": {k: {"threshold": v["threshold"],
                                    "matched_mean_f1": v["matched_mean_f1"],
                                    "max_score_diff": v["max_per_graph_metric_abs_diff"],
                                    "max_nll_diff": v["max_per_graph_teacher_forced_nll_abs_diff"]}
                                  for k,v in result["seeds"].items()},
                      "evaluation_seconds": result["evaluation_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
