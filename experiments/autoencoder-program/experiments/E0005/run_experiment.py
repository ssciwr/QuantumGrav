"""Evaluate a training-fitted parent-count cap on the frozen E0004 scorer."""

import argparse
import hashlib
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
BASE = "e915026ae4cbfee13e49042927f4cf7b5d54d2c2"
BASELINE_SHA = "441ad04bfb6b9162b64876d52d3039d38bdbc703e5493f478f63fb914b614e2a"
BASELINE_ARCHIVE_SHA = "542ab36f524cd1fb6c9e522b903159f08bf0e2a17653dee626ea502f4cc7d036"
E0004_SHA = "92412970b036e952477536427799ee6d360390f210662ab51da75ba55976215e"
E0004_ARCHIVE_SHA = "498944ed176386588d01c7936422f4c92860f898fc50c86edcfd29cee40693f2"
DECODER_SHA = "6a7163ac8a67addab4b3be40f216f6402eb65a4dfb4fd8f7f0603b6be4f10abf"
SPLIT_SHA = "6086f256266f92282f5d50e0fd09082d5052a8f0f15f2cd5f88d84bac9e64cc5"
CHECKPOINTS = {
    7: "709b2daf19a11488599155ec24b219dad6351f89ee9b2662b0e94f5ff4851842",
    17: "dd56525b1729f7f2063540f08ecd780b015bd14a803854804f72dca5b08d9d99",
}
REPLAY = {7: (0.40, 0.7994411644), 17: (0.45, 0.7953585116)}
PENALTY = 0.001
GRID = tuple(percent / 100 for percent in range(1, 100))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def locked_module(name, path, sha):
    assert digest(path) == sha
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def locked_archive(root, sha):
    path = root / "artifact-manifest.json"
    assert digest(path) == sha
    manifest = json.loads(path.read_bytes())
    entries = {item["path"]: item for item in manifest["artifacts"]}

    def verify(relative):
        item = entries[relative]
        path = root / relative
        assert path.stat().st_size == item["size_bytes"]
        assert digest(path) == item["sha256"]
        return path, item["sha256"]

    return manifest, verify


def fit_readout(codes, cover):
    features = codes.flatten(0, 1).double()
    targets = cover.sum(dim=1).flatten().double()
    mean = features.mean(dim=0)
    deviation = features.std(dim=0, correction=0)
    deviation[deviation == 0] = 1
    standardized = (features - mean) / deviation
    design = torch.cat((torch.ones_like(standardized[:, :1]), standardized), dim=1)
    penalty = torch.eye(design.shape[1], dtype=torch.float64) * PENALTY
    penalty[0, 0] = 0
    system = design.T @ design / len(design) + penalty
    rhs = design.T @ targets / len(design)
    coefficients = torch.linalg.solve(system, rhs)
    torch.testing.assert_close(system @ coefficients, rhs, atol=1e-12, rtol=0)
    return {"mean": mean.tolist(), "population_std": deviation.tolist(),
            "intercept": coefficients[0].item(), "slopes": coefficients[1:].tolist()}


def predict_count(codes, readout):
    mean, deviation, slopes = (torch.tensor(readout[key], dtype=torch.float64)
                               for key in ("mean", "population_std", "slopes"))
    counts = ((codes.double() - mean) / deviation) @ slopes + readout["intercept"]
    assert torch.isfinite(counts).all()
    return counts


def cap_counts(counts):
    index = torch.arange(counts.shape[-1])
    return torch.minimum((counts + 0.5).floor().long().clamp_min(0), index)


def capped_rollout(model, residual, threshold, caps):
    """Use the historical rollout recurrence with a per-child acceptance limit."""
    atoms = residual.shape[-1]
    states = [model.latent.expand(len(residual), -1)]
    generated = torch.zeros_like(residual, dtype=torch.bool)
    ancestors = torch.zeros_like(generated)
    for child in range(1, atoms):
        previous = torch.stack(states, dim=1)
        logits = model.base.parent_logit_mlp(model.parent_inputs(previous, child)).squeeze(-1)
        proposals = (logits + residual[:, :child, child]).sigmoid() > threshold
        blocked = torch.zeros_like(proposals)
        parents = generated[:, :child, child]
        remaining = caps[:, child].clone()
        for parent in range(child - 1, -1, -1):
            accept = proposals[:, parent] & ~blocked[:, parent] & (remaining > 0)
            parents[:, parent] = accept
            remaining -= accept.long()
            blocked |= accept.unsqueeze(-1) & ancestors[:, parent, :child]
        if child < atoms - 1:
            ancestors[:, child, :child] = blocked | parents
            states.append(model.next_state(parents, previous))
    return generated


def check_synthetic():
    from types import SimpleNamespace

    model = SimpleNamespace(
        latent=torch.zeros(1),
        base=SimpleNamespace(parent_logit_mlp=torch.zeros_like),
        parent_inputs=lambda previous, _child: previous,
        next_state=lambda _parents, previous: previous[:, 0],
    )
    residual = torch.full((1, 5, 5), 10.0)
    caps = cap_counts(torch.tensor([[9.0, -0.5, 0.5, 0.0, 1.5]]))
    assert caps.tolist() == [[0, 0, 1, 0, 2]]
    prediction = capped_rollout(model, residual, 0.5, caps)
    assert prediction[0].nonzero().tolist() == [[1, 2], [2, 4], [3, 4]]
    assert not capped_rollout(model, torch.zeros_like(residual), 0.5, caps).any()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-checkout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve(strict=True)
    main_checkout = args.main_checkout.resolve(strict=True)
    historical = main_checkout / "analysis/atom_tables/autoencoder"
    sys.path.insert(0, str(historical))
    from evaluate_decoding import metrics, pack, rollout, tune
    from test_parent_scorer import NonlinearScorer
    from train import AtomAutoencoder, get_loader, initialize, prepare, verify_nll
    import QuantumGrav.models.autoregressive_decoder as decoder

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert digest(Path(decoder.__file__)) == DECODER_SHA
    check_synthetic()
    baseline = locked_module("baseline_e0005", HERE.parents[1] / "baseline/run.py", BASELINE_SHA)
    e0004 = locked_module("e0004_e0005", HERE.parent / "E0004/run_experiment.py", E0004_SHA)
    archive_root = output.parents[1]
    _, verify_baseline = locked_archive(archive_root / "B0000/attempt-01", BASELINE_ARCHIVE_SHA)
    archive, verify_e0004 = locked_archive(archive_root / "E0004/attempt-01", E0004_ARCHIVE_SHA)
    cohort_path, cohort_sha = verify_baseline("results/cohort.json")
    baseline_provenance, baseline_provenance_sha = verify_baseline("results/manifest.json")
    reference = json.loads(baseline_provenance.read_bytes())
    historical_sha = baseline.module_digests(main_checkout, Path("analysis"))
    assert historical_sha == reference["historical_source_sha256"]
    assert baseline.SPLIT_SHA == SPLIT_SHA
    pilot = AUDIT / "experiments/minkowski64-pilot"
    folds, cohort = baseline.read_pilot(pilot)
    assert cohort == json.loads(cohort_path.read_bytes())
    assert {fold: len(values) for fold, values in folds.items()} == {"train": 384, "validation": 64}
    prepared = {fold: prepare(cover) for fold, cover in folds.items()}
    dev = prepared["validation"]
    target, eligible = dev[-2:]
    recipients = torch.arange(len(target))
    donors = recipients.roll(1)
    assert (recipients != donors).all() and len(donors.unique()) == len(recipients)
    altered = target[donors]
    assert not torch.equal(target, altered)
    baseline.write(output / "cohort.json", cohort)
    provenance = {
        "experiment": "E0005", "base_commit": BASE, "source_sha256": {
            name: digest(HERE / name) for name in ("plan.md", "run_experiment.py", "run_attempt.sh", "seal.py")
        },
        "baseline_runner_sha256": BASELINE_SHA, "E0004_runner_sha256": E0004_SHA,
        "baseline_archive_manifest_sha256": BASELINE_ARCHIVE_SHA,
        "E0004_archive_manifest_sha256": E0004_ARCHIVE_SHA,
        "baseline_provenance_sha256": baseline_provenance_sha, "baseline_cohort_sha256": cohort_sha,
        "historical_source_sha256": historical_sha, "decoder_sha256": DECODER_SHA,
        "split_sha256": SPLIT_SHA, "cohort": baseline.FOLDS,
        "pilot_metadata_sha256": {name: digest(pilot / name) for name in
                                  ("split.json", "seeds.json", "generate.jl", "generation-provenance.txt")},
        "links_bin_sha256_recorded_in_generator_provenance": baseline.LINKS_SHA,
        "python": sys.version, "python_executable": sys.executable, "platform": platform.platform(),
        "torch": torch.__version__, "device": "cpu", "threads": 1, "interop_threads": 1,
        "deterministic": True, "optimizer_steps": 0, "readout_fits_per_seed": 1,
        "readout": {"dtype": "float64", "train_atoms": 384 * 64, "ridge_penalty": PENALTY,
                    "intercept_penalized": False, "std_correction": 0, "zero_std_substitute": 1,
                    "cap_rule": "floor(x+0.5) clipped to [0, child birth index]"},
        "code_shape": [64, 16], "code_dtype": "float32", "threshold_grid": GRID,
        "threshold_selection": "highest mean free F1, lowest exact tie, strict probability > threshold",
        "shuffle": "donor indices are recipient indices rolled by one; same donor for cap and residual",
        "inputs": {},
    }
    summary = {"seeds": {}, "synthetic_cap_order_zero_and_strict_threshold_passed": True}
    differences = {name: [] for name in ("candidate_minus_control", "control_matched_minus_shuffled",
                                        "candidate_matched_minus_shuffled")}
    scorer = e0004.birth_gap_scorer(NonlinearScorer)
    for seed, checkpoint_sha in CHECKPOINTS.items():
        torch.manual_seed(seed)
        directory = output / str(seed)
        directory.mkdir()
        path, actual_sha = verify_e0004(f"{seed}/candidate/checkpoint.pt")
        assert actual_sha == checkpoint_sha
        config, config_sha = verify_baseline(f"results/{seed}/decoder.yaml")
        original_yaml = historical / "results" / str(seed) / "decoder.yaml"
        assert config_sha == digest(original_yaml)
        assert config_sha == archive["input_provenance"]["inputs"][str(seed)]["decoder_yaml_sha256"]
        assert config_sha == reference["runs"][str(seed)]["historical_input_sha256"][
            str(original_yaml.relative_to(main_checkout))]
        parsed = yaml.load(config.read_text(), Loader=get_loader())["decoder"]
        assert parsed["parent_birth_position"] and parsed["parent_step_context"]
        base, latent, _ = initialize(parsed, seed, baseline.ATOMS)
        model = scorer(AtomAutoencoder(base, latent, 48, birth_only=False))
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        model.load_state_dict(checkpoint["model"])
        model.eval().requires_grad_(False)
        provenance["inputs"][str(seed)] = {
            "checkpoint": str(path), "checkpoint_sha256": checkpoint_sha, "epoch": checkpoint["epoch"],
            "decoder_yaml": str(config), "decoder_yaml_sha256": config_sha,
        }
        codes = {fold: model.encode(*values[:3]) for fold, values in prepared.items()}
        for fold, values in codes.items():
            assert values.shape == (len(folds[fold]), 64, 16) and values.dtype == torch.float32
            assert torch.isfinite(values).all()
        tick = time.perf_counter()
        readout = fit_readout(codes["train"], folds["train"])
        fit_seconds = time.perf_counter() - tick
        readout_path = directory / "readout.json"
        baseline.write(readout_path, readout)
        readout_sha = digest(readout_path)
        readout = json.loads(readout_path.read_bytes())
        provenance["inputs"][str(seed)].update(readout=str(readout_path), readout_sha256=readout_sha)
        baseline.write(output / "provenance.json", provenance)
        dev_codes = codes["validation"]
        continuous = predict_count(dev_codes, readout)
        caps = cap_counts(continuous)
        assert (caps >= 0).all() and (caps <= torch.arange(64)).all()
        target_count = target.sum(dim=1)
        seed_result = {
            "readout_fit_seconds": fit_seconds, "readout_sha256": readout_sha,
            "development_count_mae": (continuous - target_count).abs().mean().item(),
            "development_rounded_exact_fraction": (caps == target_count).double().mean().item(),
            "arms": {},
        }
        residual = model.residual(dev_codes)
        control_sweep, control_threshold = tune(model, residual, target)
        candidate_sweep = []
        maximal = torch.arange(64).expand_as(caps)
        for threshold in GRID:
            prediction = capped_rollout(model, residual, threshold, caps)
            assert (prediction.sum(dim=1) <= caps).all()
            candidate_sweep.append({"threshold": threshold, **pack(metrics(prediction.unsqueeze(1), target))})
        candidate_threshold = max(candidate_sweep, key=lambda row: row["f1"])["threshold"]
        best_control = max(control_sweep, key=lambda row: row["f1"])
        assert control_threshold == REPLAY[seed][0]
        assert abs(best_control["f1"] - REPLAY[seed][1]) <= 1e-6
        baseline.write(directory / "validation_sweep.json", {
            "control": {"threshold": control_threshold, "grid": control_sweep},
            "candidate": {"threshold": candidate_threshold, "grid": candidate_sweep},
        })
        verify_nll(model, dev)
        rows = [{"sample_id": row["sample_id"], "source_group": row["source_group"],
                 "donor_id": cohort["validation"][donors[i]]["sample_id"]}
                for i, row in enumerate(cohort["validation"])]
        for condition, condition_codes in (("matched", dev_codes), ("shuffled", dev_codes[donors])):
            condition_residual = model.residual(condition_codes)
            condition_caps = cap_counts(predict_count(condition_codes, readout))
            expected_caps = caps if condition == "matched" else caps[donors]
            assert torch.equal(condition_caps, expected_caps)
            assert torch.equal(condition_residual, residual if condition == "matched" else residual[donors])
            nll = model.nll(condition_residual, target, eligible)
            assert torch.isfinite(nll).all()
            for arm, threshold in (("control", control_threshold), ("candidate", candidate_threshold)):
                reference_cover = rollout(model, condition_residual, threshold)
                assert torch.equal(capped_rollout(model, condition_residual, threshold, maximal),
                                   reference_cover)

                def generate(code_residual, donor_codes):
                    if arm == "control":
                        return rollout(model, code_residual, threshold), None
                    limits = cap_counts(predict_count(donor_codes, readout))
                    return capped_rollout(model, code_residual, threshold, limits), limits

                def score(scoring_targets):
                    cover, limits = generate(condition_residual, condition_codes)
                    return cover, limits, metrics(cover.unsqueeze(1), scoring_targets)

                predicted, limits, scores = score(target)
                regenerated, changed_limits, rescored = score(altered)
                assert torch.equal(predicted, regenerated)
                assert not torch.equal(scores["f1"], rescored["f1"])
                if arm == "candidate":
                    assert torch.equal(limits, changed_limits) and torch.equal(limits, condition_caps)
                    assert (predicted.sum(dim=1) <= limits).all()
                valid = baseline.valid_cover(predicted)
                assert valid.all()
                torch.save(predicted, directory / f"{arm}_{condition}_cover.pt")
                result = seed_result["arms"].setdefault(arm, {"threshold": threshold, "conditions": {}})
                result["conditions"][condition] = {
                    **pack(scores), "mean_teacher_forced_link_nll": nll.double().mean().item(),
                    "valid_ordered_covers": int(valid.sum()), "maximal_cap_exact_control_match": True,
                    "target_perturbation_predictions_exact": True,
                    **({"target_perturbation_caps_exact": True} if arm == "candidate" else {}),
                }
                for i, row in enumerate(rows):
                    row.setdefault(arm, {})[condition] = {
                        **{metric: values[i, 0].item() for metric, values in scores.items()},
                        "teacher_forced_link_nll": nll[i].item(), "valid_ordered_cover": valid[i].item(),
                    }
                if condition == "matched":
                    sweep = control_sweep if arm == "control" else candidate_sweep
                    assert pack(scores)["f1"] == max(row["f1"] for row in sweep)
                    generate(condition_residual, condition_codes)
                    timings = []
                    for _ in range(5):
                        tick = time.perf_counter()
                        generate(condition_residual, condition_codes)
                        timings.append(time.perf_counter() - tick)
                    result["warm_rollout_seconds"] = timings
                    result["median_warm_rollout_seconds"] = median(timings)
                    print(f"Seed {seed} {arm} cutoff {threshold:.2f} F1 {pack(scores)['f1']:.10f}",
                          flush=True)
        for name, first, second in (
            ("candidate_minus_control", ("candidate", "matched"), ("control", "matched")),
            ("control_matched_minus_shuffled", ("control", "matched"), ("control", "shuffled")),
            ("candidate_matched_minus_shuffled", ("candidate", "matched"), ("candidate", "shuffled")),
        ):
            differences[name].append([row[first[0]][first[1]]["f1"] - row[second[0]][second[1]]["f1"]
                                      for row in rows])
        baseline.write(directory / "per_graph.json", rows)
        summary["seeds"][str(seed)] = seed_result
    summary["paired"] = {name: baseline.bootstrap(values) for name, values in differences.items()}
    primary = summary["paired"]["candidate_minus_control"]
    summary["qualifies"] = (primary["mean_delta"] >= 0.005 and min(primary["seed_deltas"].values()) > 0
                            and primary["interval_95"][0] > 0)
    baseline.write(output / "summary.json", summary)


if __name__ == "__main__":
    main()
