"""E0001 fixed-checkpoint comparison on the original development fold."""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import platform
import sys
import time
from pathlib import Path
from statistics import median

import torch
import yaml

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parents[3]
BASELINE = AUDIT / "experiments/autoencoder-program/baseline"
B0000_SHA = "542ab36f524cd1fb6c9e522b903159f08bf0e2a17653dee626ea502f4cc7d036"
RUNNER_SHA = "441ad04bfb6b9162b64876d52d3039d38bdbc703e5493f478f63fb914b614e2a"
CHECKPOINTS = {
    7: "a237244e34761f6c4e958fed4818fc3ec6c5f6ac0b3c48d0b6de28cb76451fc5",
    17: "336a1dd6007301beb612d12d618b995cac7a54303087695db59de0d05213a546",
}


def select_parents(logits, threshold, ancestors):
    """Ancestors are indexed by descendant, then ancestor."""
    proposals = logits.sigmoid() > threshold
    newest_first = logits.flip((1,))
    rank = logits.size(1) - 1 - newest_first.argsort(dim=1, descending=True, stable=True)
    parents = torch.zeros_like(proposals)
    blocked = torch.zeros_like(proposals)
    parent_ancestors = torch.zeros_like(proposals)
    graphs = torch.arange(len(logits))
    descendants = ancestors.transpose(1, 2)
    for indices in rank.unbind(1):
        accept = proposals[graphs, indices] & ~blocked[graphs, indices]
        parents[graphs, indices] = accept
        older = ancestors[graphs, indices]
        newer = descendants[graphs, indices]
        parent_ancestors |= accept[:, None] & older
        blocked |= accept[:, None] & (older | newer)
    return parents, parent_ancestors


def score_order_rollout(model, residual, threshold):
    states = [model.latent.expand(len(residual), -1)]
    generated = torch.zeros_like(residual, dtype=torch.bool)
    ancestors = torch.zeros_like(generated)
    atoms = residual.shape[-1]
    for child in range(1, atoms):
        previous = torch.stack(states, dim=1)
        logits = model.base.parent_logit_mlp(model.parent_inputs(previous, child)).squeeze(-1)
        logits = logits + residual[:, :child, child]
        parents, parent_ancestors = select_parents(logits, threshold, ancestors[:, :child, :child])
        generated[:, :child, child] = parents
        if child < atoms - 1:
            ancestors[:, child, :child] = parent_ancestors | parents
            states.append(model.next_state(parents, previous))
    return generated


def check_priority():
    # 0 precedes 1. Node 2 is incomparable with both.
    logits = torch.tensor([[3., 2., 1.], [2., 3., 1.], [3., 3., 1.], [3., 2., 0.]])
    ancestors = torch.zeros(4, 3, 3, dtype=torch.bool)
    ancestors[:, 1, 0] = True
    parents, closure = select_parents(logits, 0.5, ancestors)
    assert parents.tolist() == [[True, False, True], [False, True, True],
                                [False, True, True], [True, False, False]]
    assert closure.tolist() == [[False, False, False], [True, False, False],
                                [True, False, False], [False, False, False]]
    return ["older higher", "newer higher", "newest exact ties", "strict threshold", "generated closure"]


def load_baseline():
    source = BASELINE / "run.py"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == RUNNER_SHA
    spec = importlib.util.spec_from_file_location("e0001_baseline", source)
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    return baseline


def read_json(path):
    return json.loads(path.read_bytes())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-checkout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    b0000 = output.parents[1] / "B0000/attempt-01"
    historical = args.main_checkout / "analysis/atom_tables/autoencoder"
    sys.path.insert(0, str(historical))
    from evaluate_decoding import metrics, pack, rollout, tune
    from test_parent_scorer import NonlinearScorer
    from train import AtomAutoencoder, get_loader, initialize, prepare, verify_nll
    import QuantumGrav.models.autoregressive_decoder as decoder

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    baseline = load_baseline()
    priority_checks = check_priority()
    assert baseline.digest(Path(decoder.__file__)) == baseline.DECODER_SHA
    archive_manifest = b0000 / "artifact-manifest.json"
    assert baseline.digest(archive_manifest) == B0000_SHA
    archive_results = b0000 / "results"
    archive_files = {item["path"]: item for item in read_json(archive_manifest)["artifacts"]}

    def verify_archive_input(path):
        entry = archive_files[str(path.relative_to(b0000))]
        assert path.stat().st_size == entry["size_bytes"]
        assert baseline.digest(path) == entry["sha256"]

    verify_archive_input(archive_results / "cohort.json")
    verify_archive_input(archive_results / "manifest.json")
    b0000_provenance = read_json(archive_results / "manifest.json")
    historical_digests = baseline.module_digests(args.main_checkout, Path("analysis"))
    assert historical_digests == b0000_provenance["historical_source_sha256"]
    pilot = AUDIT / "experiments/minkowski64-pilot"
    folds, cohort = baseline.read_pilot(pilot)
    assert cohort == read_json(archive_results / "cohort.json")
    target = folds["validation"]
    development = prepare(target)
    donor_indices = torch.arange(len(target)).roll(1)
    assert (donor_indices != torch.arange(len(target))).all()
    assert len(donor_indices.unique()) == len(target)
    baseline.write(output / "cohort.json", cohort)
    start = time.perf_counter()
    summary = {"seeds": {}, "checks": {"priority": priority_checks, "cohort_equal_to_B0000": True}}
    provenance = {
        "experiment": "E0001", "base_commit": "a6b54808e6340e252744ed56c5e88efaa6fb6249",
        "device": "cpu", "threads": 1, "interop_threads": 1, "deterministic": True,
        "optimizer_steps": 0, "code_shape_per_graph": [64, 16], "code_dtype": "float32",
        "python": sys.version, "python_executable": sys.executable, "platform": platform.platform(),
        "packages": {name: importlib.metadata.version(name) for name in
                     ("torch", "torch-geometric", "numpy", "PyYAML", "zarr", "jsonschema")},
        "split_sha256": baseline.SPLIT_SHA,
        "pilot_metadata_sha256": {name: baseline.digest(pilot / name) for name in
                                  ("split.json", "seeds.json", "generate.jl", "generation-provenance.txt")},
        "reader": "B0000 read_pilot, 384 train and 64 development fingerprint-verified payloads",
        "cohort_sha256": baseline.digest(archive_results / "cohort.json"),
        "b0000_manifest": str(archive_manifest), "b0000_manifest_sha256": B0000_SHA,
        "inputs": {}, "baseline_run_sha256": RUNNER_SHA,
        "experiment_source_sha256": {name: baseline.digest(HERE / name) for name in
                                     ("plan.md", "run_experiment.py", "run_attempt.sh", "seal.py")},
        "audit_source_sha256": baseline.module_digests(AUDIT, Path("QuantumGravPy/src")),
        "historical_source_sha256": historical_digests,
    }
    paired = {condition: [] for condition in ("matched", "shuffled")}
    policies = {"newest_first": rollout, "score_order": score_order_rollout}

    for seed, checkpoint_sha in CHECKPOINTS.items():
        seed_dir = output / str(seed)
        seed_dir.mkdir()
        decoder_config = archive_results / str(seed) / "decoder.yaml"
        checkpoint_path = archive_results / str(seed) / "mlp_residual/checkpoint.pt"
        assert baseline.digest(checkpoint_path) == checkpoint_sha
        verify_archive_input(decoder_config)
        config = yaml.load(decoder_config.read_text(), Loader=get_loader())["decoder"]
        assert config["parent_birth_position"] and config["parent_step_context"]
        torch.manual_seed(seed)
        base, latent, _ = initialize(config, seed, baseline.ATOMS)
        model = NonlinearScorer(AtomAutoencoder(base, latent, 48, birth_only=False))
        checkpoint = torch.load(checkpoint_path, weights_only=True, map_location="cpu")
        model.load_state_dict(checkpoint["model"])
        model.eval().requires_grad_(False)
        codes = model.encode(*development[:3])
        assert codes.shape == (len(target), 64, 16) and codes.dtype == torch.float32
        assert torch.isfinite(codes).all()
        residuals = {"matched": model.residual(codes), "shuffled": model.residual(codes[donor_indices])}
        assert all(torch.isfinite(scores).all() for scores in residuals.values())
        verify_nll(model, development)
        nll = model.nll(residuals["matched"], *development[-2:])
        provenance["inputs"][str(seed)] = {
            "checkpoint": str(checkpoint_path), "checkpoint_sha256": checkpoint_sha,
            "epoch": checkpoint["epoch"], "decoder_config": str(decoder_config),
            "decoder_config_sha256": baseline.digest(decoder_config),
        }
        seed_summary = {"teacher_forced_mean_summed_link_nll": nll.double().mean().item(),
                        "teacher_forced_reference_verified": True}
        rows = [{"sample_id": row["sample_id"],
                 "donor_id": cohort["validation"][donor_indices[i]]["sample_id"],
                 "teacher_forced_link_nll": nll[i].item()}
                for i, row in enumerate(cohort["validation"])]
        altered = target.roll(1, dims=0)
        assert not torch.equal(target, altered)
        for name, policy in policies.items():
            if name == "newest_first":
                sweep, threshold = tune(model, residuals["matched"], target)
                epoch, threshold_ref, f1_ref = baseline.REFERENCES[seed]["mlp_residual"]
                assert checkpoint["epoch"] == epoch and threshold == threshold_ref
                assert abs(max(row["f1"] for row in sweep) - f1_ref) <= 1e-6
            else:
                sweep = []
                for percent in range(1, 100):
                    threshold = percent / 100
                    predicted = policy(model, residuals["matched"], threshold)
                    sweep.append({"threshold": threshold, **pack(metrics(predicted.unsqueeze(1), target))})
                threshold = max(sweep, key=lambda row: row["f1"])["threshold"]
            baseline.write(seed_dir / f"{name}_sweep.json", {"threshold": threshold, "rows": sweep})
            seed_summary[name] = {"threshold": threshold}
            for condition, residual in residuals.items():
                def score_targets(scoring_targets):
                    predictions = policy(model, residual, threshold)
                    return predictions, metrics(predictions.unsqueeze(1), scoring_targets)

                predicted, scores = score_targets(target)
                valid = baseline.valid_cover(predicted)
                assert valid.all()
                if condition == "matched":
                    regenerated, rescored = score_targets(altered)
                    assert torch.equal(predicted, regenerated)
                    assert not torch.equal(scores["f1"], rescored["f1"])
                    assert pack(scores)["f1"] == max(row["f1"] for row in sweep)
                    seed_summary[name]["targets_changed_prediction_identical"] = True
                seed_summary[name][condition] = {**pack(scores), "valid_ordered_covers": int(valid.sum())}
                torch.save(predicted, seed_dir / f"{name}_{condition}_cover.pt")
                for i, row in enumerate(rows):
                    row.setdefault(condition, {})[name] = {
                        **{metric: value[i, 0].item() for metric, value in scores.items()},
                        "valid_ordered_cover": valid[i].item(),
                    }
            print(f"Seed {seed} {name} threshold {threshold:.2f} "
                  f"matched F1 {seed_summary[name]['matched']['f1']:.10f}", flush=True)

        timings = {name: [] for name in policies}
        for name, policy in policies.items():
            policy(model, residuals["matched"], seed_summary[name]["threshold"])
        for _ in range(5):
            for name, policy in policies.items():
                tick = time.perf_counter()
                policy(model, residuals["matched"], seed_summary[name]["threshold"])
                timings[name].append(time.perf_counter() - tick)
        for name, seconds in timings.items():
            seed_summary[name]["warmed_rollout_seconds"] = seconds
            seed_summary[name]["median_rollout_seconds"] = median(seconds)
        seed_summary["candidate_control_median_ratio"] = median(timings["score_order"]) / median(timings["newest_first"])
        baseline.write(seed_dir / "per_graph.json", rows)
        for condition, differences in paired.items():
            differences.append([row[condition]["score_order"]["f1"] -
                                row[condition]["newest_first"]["f1"] for row in rows])
        summary["seeds"][str(seed)] = seed_summary
    summary["paired_score_order_minus_newest_first"] = {
        condition: baseline.bootstrap(differences) for condition, differences in paired.items()
    }
    matched = summary["paired_score_order_minus_newest_first"]["matched"]
    summary["runtime_guardrail_passed"] = all(result["candidate_control_median_ratio"] <= 8
                                             for result in summary["seeds"].values())
    summary["qualifies"] = (matched["mean_delta"] >= 0.005 and min(matched["seed_deltas"].values()) > 0
                            and matched["interval_95"][0] > 0 and summary["runtime_guardrail_passed"])
    summary["evaluation_seconds"] = time.perf_counter() - start
    baseline.write(output / "provenance.json", provenance)
    baseline.write(output / "summary.json", summary)


if __name__ == "__main__":
    main()
