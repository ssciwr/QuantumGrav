"""E0002 paired joint and frozen-encoder continuation of locked B0000 weights."""

import argparse
import copy
import csv
import hashlib
import importlib.metadata
import importlib.util
import json
import platform
import sys
import time
from pathlib import Path
from statistics import mean, median

import torch
import yaml

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parents[3]
BASELINE = AUDIT / "experiments/autoencoder-program/baseline/run.py"
BASELINE_SHA = "441ad04bfb6b9162b64876d52d3039d38bdbc703e5493f478f63fb914b614e2a"
ARCHIVE_SHA = "542ab36f524cd1fb6c9e522b903159f08bf0e2a17653dee626ea502f4cc7d036"
CHECKPOINTS = {
    7: "a237244e34761f6c4e958fed4818fc3ec6c5f6ac0b3c48d0b6de28cb76451fc5",
    17: "336a1dd6007301beb612d12d618b995cac7a54303087695db59de0d05213a546",
}
EPOCHS = 60
BATCH = 32
LEARNING_RATE = 0.001
CLIP = 10
HEAD = ("query.", "key.", "mlp.")
ENCODER = ("first.", "second.")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def load_baseline():
    assert digest(BASELINE) == BASELINE_SHA
    spec = importlib.util.spec_from_file_location("e0002_baseline", BASELINE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@torch.no_grad()
def encode(model, inputs):
    codes = model.encode(*inputs[:3])
    assert codes.shape == (len(inputs[0]), 64, 16) and codes.dtype == torch.float32
    assert torch.isfinite(codes).all()
    return codes


def fit(model, arm, seed, train_batch, validation_loss, directory, source_state):
    trainable = HEAD + ENCODER if arm == "joint" else HEAD
    model.requires_grad_(False)
    params = []
    for name, value in model.named_parameters():
        if name.startswith(trainable):
            params.append(value.requires_grad_(True))
    optimizer = torch.optim.Adam(params, lr=LEARNING_RATE)
    order = torch.Generator(device="cpu").manual_seed(seed)
    checkpoint_path = directory / "checkpoint.pt"
    best = float("inf")
    trace = []
    encoder_gradient_max = dict.fromkeys(ENCODER, 0.0)
    started = time.perf_counter()
    with (directory / "learning_curve.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "mean_train_nll_during_updates", "mean_validation_nll"])
        for epoch in range(EPOCHS + 1):
            training = []
            if epoch:
                model.train()
                for indices in torch.randperm(384, generator=order).split(BATCH):
                    optimizer.zero_grad(set_to_none=True)
                    loss = train_batch(model, indices, arm == "joint")
                    loss.mean().backward()
                    for name, parameter in model.named_parameters():
                        if name.startswith(ENCODER) and parameter.grad is not None:
                            block = name.split(".")[0] + "."
                            encoder_gradient_max[block] = max(
                                encoder_gradient_max[block], parameter.grad.abs().max().item())
                    torch.nn.utils.clip_grad_norm_(params, CLIP, error_if_nonfinite=True)
                    optimizer.step()
                    trace.append(indices.tolist())
                    training.extend(loss.detach().tolist())
            model.eval()
            with torch.no_grad():
                value = validation_loss(model, arm == "joint").mean().item()
            assert value < float("inf")
            if value < best:
                best = value
                torch.save({"model": model.state_dict(), "epoch": epoch, "validation_nll": best},
                           checkpoint_path)
            writer.writerow([epoch, mean(training) if training else "", value])
            stream.flush()
            if epoch % 20 == 0:
                print(f"Seed {seed} {arm} epoch {epoch}: {value:.6f}", flush=True)

    def changes():
        state = model.state_dict()
        for name, value in state.items():
            if not name.startswith(trainable):
                assert torch.equal(value, source_state[name]), name
        return {block: max((state[name] - source_state[name]).abs().max().item()
                           for name in state if name.startswith(block)) for block in ENCODER}

    final_changes = changes()
    assert all(value > 0 for value in final_changes.values()) == (arm == "joint")
    assert all(value > 0 for value in encoder_gradient_max.values()) == (arm == "joint")
    assert len(trace) == EPOCHS * (384 // BATCH)
    for offset in range(0, len(trace), 384 // BATCH):
        assert sorted(index for batch in trace[offset:offset + 384 // BATCH] for index in batch) == list(range(384))
    selected = torch.load(checkpoint_path, weights_only=True, map_location="cpu")
    model.load_state_dict(selected["model"])
    selected_changes = changes()
    assert all(value > 0 for value in selected_changes.values()) == (arm == "joint" and selected["epoch"] > 0)
    del selected["model"]
    return {**selected, "fit_seconds": time.perf_counter() - started,
            "optimizer_steps": len(trace), "encoder_gradient_max": encoder_gradient_max,
            "encoder_final_change_max": final_changes, "encoder_selected_change_max": selected_changes,
            "non_trainable_state_exact_final_and_selected": True,
            "checkpoint": str(checkpoint_path), "checkpoint_sha256": digest(checkpoint_path)}, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-checkout", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve(strict=True)
    b0000 = output.parents[1] / "B0000/attempt-01"
    archive_results = b0000 / "results"
    archive_manifest = b0000 / "artifact-manifest.json"
    assert digest(archive_manifest) == ARCHIVE_SHA
    archived_files = {item["path"]: item for item in read(archive_manifest)["artifacts"]}

    def verify_archive_input(path):
        item = archived_files[str(path.relative_to(b0000))]
        assert path.stat().st_size == item["size_bytes"]
        assert digest(path) == item["sha256"]
        return item["sha256"]

    historical = args.main_checkout / "analysis/atom_tables/autoencoder"
    sys.path.insert(0, str(historical))
    from evaluate_decoding import metrics, pack, rollout
    from test_parent_scorer import NonlinearScorer, cache_likelihood, collate, link_nll, select_threshold
    from train import AtomAutoencoder, get_loader, initialize, prepare, verify_nll
    import QuantumGrav.models.autoregressive_decoder as decoder

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    baseline = load_baseline()
    assert digest(Path(decoder.__file__)) == baseline.DECODER_SHA
    cohort_sha = verify_archive_input(archive_results / "cohort.json")
    archive_provenance_sha = verify_archive_input(archive_results / "manifest.json")
    archived_provenance = read(archive_results / "manifest.json")
    historical_source = baseline.module_digests(args.main_checkout, Path("analysis"))
    assert historical_source == archived_provenance["historical_source_sha256"]
    pilot = AUDIT / "experiments/minkowski64-pilot"
    folds, cohort = baseline.read_pilot(pilot)
    assert cohort == read(archive_results / "cohort.json")
    prepared = {fold: prepare(cover) for fold, cover in folds.items()}
    baseline.write(output / "cohort.json", cohort)
    settings = {
        "epochs": EPOCHS, "batch_size": BATCH, "learning_rate": LEARNING_RATE,
        "gradient_clip_norm": CLIP, "optimizer": "fresh Adam", "trainable": {
            "joint": ["first", "second", "query", "key", "mlp"],
            "frozen": ["query", "key", "mlp"], "B0000": []},
        "checkpoint_rule": "earliest minimum full development mean summed link NLL, including epoch 0",
        "threshold_rule": "lowest maximizer of development mean free F1 on grid",
        "threshold_grid": [n / 100 for n in range(1, 100)],
        "device": "cpu", "threads": 1, "interop_threads": 1, "deterministic": True,
        "code_shape_per_graph": [64, 16], "code_dtype": "float32",
    }
    provenance = {
        "experiment": "E0002", "base_commit": "61541c142f5005ed77f97781c59aedc757728a96",
        "python": sys.version, "python_executable": sys.executable, "platform": platform.platform(),
        "packages": {name: importlib.metadata.version(name) for name in
                     ("torch", "torch-geometric", "numpy", "PyYAML", "zarr", "jsonschema")},
        "B0000_archive_manifest": str(archive_manifest), "B0000_archive_manifest_sha256": ARCHIVE_SHA,
        "B0000_provenance_sha256": archive_provenance_sha, "B0000_cohort_sha256": cohort_sha,
        "split_sha256": baseline.SPLIT_SHA,
        "pilot_metadata_sha256": {name: baseline.digest(pilot / name) for name in
                                  ("split.json", "seeds.json", "generate.jl", "generation-provenance.txt")},
        "cohort": "B0000 restricted reader and exact archived cohort equality",
        "links_bin_sha256_recorded_in_generator_provenance": baseline.LINKS_SHA,
        "baseline_run_sha256": BASELINE_SHA,
        "historical_source_sha256": historical_source,
        "audit_source_sha256": baseline.module_digests(AUDIT, Path("QuantumGravPy/src")),
        "experiment_source_sha256": {name: digest(HERE / name) for name in
                                     ("plan.md", "run_experiment.py", "run_attempt.sh", "seal.py")},
        "settings": settings, "inputs": {},
    }
    baseline.write(output / "provenance.json", provenance)
    dev = prepared["validation"]
    target = dev[-2]
    recipients = torch.arange(len(target))
    donors = recipients.roll(1)
    assert (donors != recipients).all() and len(donors.unique()) == len(recipients)
    altered = target[donors]
    assert not torch.equal(target, altered)
    contrasts = {
        "joint_minus_B0000": (("joint", "matched"), ("B0000", "matched")),
        "joint_minus_frozen": (("joint", "matched"), ("frozen", "matched")),
        "frozen_minus_B0000": (("frozen", "matched"), ("B0000", "matched")),
        "joint_matched_minus_shuffled": (("joint", "matched"), ("joint", "shuffled")),
    }
    differences = {name: [] for name in contrasts}
    summary = {"seeds": {}}
    started = time.perf_counter()
    for seed, checkpoint_sha in CHECKPOINTS.items():
        seed_dir = output / str(seed)
        seed_dir.mkdir()
        original = archive_results / str(seed)
        config = original / "decoder.yaml"
        source_path = original / "mlp_residual/checkpoint.pt"
        config_sha = verify_archive_input(config)
        assert verify_archive_input(source_path) == checkpoint_sha
        original_yaml = historical / "results" / str(seed) / "decoder.yaml"
        assert config_sha == digest(original_yaml)
        assert config_sha == archived_provenance["runs"][str(seed)]["historical_input_sha256"][
            str(original_yaml.relative_to(args.main_checkout))]
        parsed = yaml.load(config.read_text(), Loader=get_loader())["decoder"]
        assert parsed["parent_birth_position"] and parsed["parent_step_context"]
        torch.manual_seed(seed)
        base, latent, _ = initialize(parsed, seed, baseline.ATOMS)
        incumbent = NonlinearScorer(AtomAutoencoder(base, latent, 48, birth_only=False))
        checkpoint = torch.load(source_path, weights_only=True, map_location="cpu")
        source_state = checkpoint["model"]
        incumbent.load_state_dict(source_state)
        incumbent.eval().requires_grad_(False)
        models = {"B0000": incumbent, "frozen": copy.deepcopy(incumbent), "joint": copy.deepcopy(incumbent)}
        source_epoch, locked_threshold, locked_f1 = baseline.REFERENCES[seed]["mlp_residual"]
        assert checkpoint["epoch"] == source_epoch
        initial_codes = {fold: encode(incumbent, data) for fold, data in prepared.items()}
        cache = {fold: cache_likelihood(incumbent, data, initial_codes[fold], BATCH)
                 for fold, data in prepared.items()}
        provenance["inputs"][str(seed)] = {
            "source_checkpoint": str(source_path), "source_checkpoint_sha256": checkpoint_sha,
            "source_epoch": source_epoch, "decoder_yaml": str(config), "decoder_yaml_sha256": config_sha,
            "teacher_forced_cache": {
                "storage": "in-memory per seed",
                "cache_key": {
                    "source_checkpoint_sha256": checkpoint_sha, "split_sha256": baseline.SPLIT_SHA,
                    "ordered_cohort_sha256": cohort_sha, "decoder_yaml_sha256": config_sha,
                    "decoder_sha256": baseline.DECODER_SHA, "historical_source_sha256": historical_source,
                    "runner_sha256": provenance["experiment_source_sha256"]["run_experiment.py"],
                },
                "folds_and_counts": baseline.FOLDS,
                "free_rollout_access": False,
            },
        }
        baseline.write(output / "provenance.json", provenance)
        validation_batch = collate(cache["validation"], list(range(len(target))))

        def train_batch(model, indices, joint):
            score_data = collate(cache["train"], indices.tolist())
            if joint:
                codes = model.encode(*(part[indices] for part in prepared["train"][:3]))
                assert codes.requires_grad and codes.shape == (len(indices), 64, 16)
                score_data = (codes, *score_data[1:])
            return link_nll(model, score_data)

        def validation_loss(model, joint):
            score_data = (encode(model, dev), *validation_batch[1:]) if joint else validation_batch
            return link_nll(model, score_data)

        @torch.no_grad()
        def verify_cached(model):
            check = {}
            nlls = {}
            for fold, data in prepared.items():
                codes = encode(model, data)
                if model is not models["joint"]:
                    assert torch.equal(codes, initial_codes[fold])
                cached = collate(cache[fold], list(range(len(codes))))
                likelihood = link_nll(model, (codes, *cached[1:]))
                original_nll = model.nll(model.residual(codes), *data[-2:])
                torch.testing.assert_close(likelihood, original_nll)
                check[fold] = (likelihood - original_nll).abs().max().item()
                nlls[fold] = likelihood
            return check, nlls

        with torch.no_grad():
            initial_residual = incumbent.residual(initial_codes["validation"])
            prediction = rollout(incumbent, initial_residual, locked_threshold)
            initial_checks = {}
            initial_nll = {}
            for arm, model in models.items():
                assert model.state_dict().keys() == source_state.keys()
                assert all(torch.equal(value, source_state[name]) for name, value in model.state_dict().items())
                initial_checks[arm], nlls = verify_cached(model)
                initial_nll[arm] = nlls
                residual = model.residual(encode(model, dev))
                assert torch.equal(initial_residual, residual)
                assert torch.equal(prediction, rollout(model, residual, locked_threshold))
            for arm in ("frozen", "joint"):
                assert all(torch.equal(initial_nll[arm][fold], initial_nll["B0000"][fold]) for fold in prepared)
                assert torch.equal(validation_loss(models[arm], arm == "joint"), initial_nll[arm]["validation"])
        fit_results = {"B0000": {"epoch": source_epoch, "fit_seconds": 0.0, "optimizer_steps": 0,
                                  "checkpoint": str(source_path), "checkpoint_sha256": checkpoint_sha}}
        traces = {}
        for arm in ("frozen", "joint"):
            directory = seed_dir / arm
            directory.mkdir()
            fit_results[arm], traces[arm] = fit(models[arm], arm, seed, train_batch,
                                                validation_loss, directory, source_state)
        assert traces["frozen"] == traces["joint"]
        baseline.write(seed_dir / "executed_update_order.json", traces)
        seed_summary = {"arms": {}, "checks": {
            "initial_state_loss_residual_and_prediction_exact": True,
            "same_actual_update_order": True, "equal_number_of_updates": True,
            "initial_cached_vs_original_nll_max_abs": initial_checks,
            "cohort_equal_to_B0000": True, "identical_recipient_ids_order": True,
        }}
        rows = [{"sample_id": row["sample_id"], "donor_id": cohort["validation"][donors[i]]["sample_id"]}
                for i, row in enumerate(cohort["validation"])]
        with torch.no_grad():
            for arm, model in models.items():
                model.eval().requires_grad_(False)
                if arm == "B0000":
                    assert all(torch.equal(value, source_state[name])
                               for name, value in model.state_dict().items())
                check, nlls = verify_cached(model)
                verify_nll(model, dev)
                codes = encode(model, dev)
                directory = seed_dir / arm
                if arm == "B0000":
                    directory.mkdir()
                    selection = {"threshold": locked_threshold, "validation_free_f1": locked_f1}
                else:
                    selection = select_threshold(model, codes, target, directory)
                    assert nlls["validation"].mean().item() == fit_results[arm]["validation_nll"]
                threshold = selection["threshold"]
                arm_result = {**fit_results[arm], **selection, "cached_vs_original_nll_max_abs": check,
                              "historical_sequential_nll_verified": True, "conditions": {}}
                for condition, condition_codes in (("matched", codes), ("shuffled", codes[donors])):
                    residual = model.residual(condition_codes)

                    def score_targets(scoring_targets):
                        cover = rollout(model, residual, threshold)
                        return cover, metrics(cover.unsqueeze(1), scoring_targets)

                    predicted, scores = score_targets(target)
                    regenerated, rescored = score_targets(altered)
                    assert torch.equal(predicted, regenerated)
                    assert not torch.equal(scores["f1"], rescored["f1"])
                    valid = baseline.valid_cover(predicted)
                    assert valid.all()
                    nll = model.nll(residual, *dev[-2:])
                    if condition == "matched":
                        torch.testing.assert_close(nll, nlls["validation"])
                        assert abs(pack(scores)["f1"] - selection["validation_free_f1"]) <= (
                            1e-6 if arm == "B0000" else 0)
                    arm_result["conditions"][condition] = {
                        **pack(scores), "mean_teacher_forced_link_nll": nll.double().mean().item(),
                        "valid_ordered_covers": int(valid.sum()), "target_perturbation_predictions_exact": True,
                    }
                    torch.save(predicted, directory / f"{condition}_cover.pt")
                    for i, row in enumerate(rows):
                        row.setdefault(arm, {})[condition] = {
                            **{metric: values[i, 0].item() for metric, values in scores.items()},
                            "teacher_forced_link_nll": nll[i].item(), "valid_ordered_cover": valid[i].item(),
                        }

                def infer():
                    return rollout(model, model.residual(encode(model, dev)), threshold)

                infer()
                timings = []
                for _ in range(5):
                    tick = time.perf_counter()
                    infer()
                    timings.append(time.perf_counter() - tick)
                arm_result["warmed_inference_seconds"] = timings
                arm_result["median_warmed_inference_seconds"] = median(timings)
                seed_summary["arms"][arm] = arm_result
                print(f"Seed {seed} {arm} epoch {arm_result['epoch']} cutoff {threshold:.2f} "
                      f"matched F1 {arm_result['conditions']['matched']['f1']:.10f}", flush=True)
        for name, ((a, ac), (b, bc)) in contrasts.items():
            differences[name].append([row[a][ac]["f1"] - row[b][bc]["f1"] for row in rows])
        baseline.write(seed_dir / "per_graph.json", rows)
        summary["seeds"][str(seed)] = seed_summary
        baseline.write(output / "summary.json", summary)
    summary["paired"] = {name: baseline.bootstrap(deltas) for name, deltas in differences.items()}
    primary = summary["paired"]["joint_minus_B0000"]
    summary["qualifies"] = (primary["mean_delta"] >= 0.005 and min(primary["seed_deltas"].values()) > 0
                            and primary["interval_95"][0] > 0)
    summary["evaluation_and_fitting_seconds"] = time.perf_counter() - started
    baseline.write(output / "summary.json", summary)


if __name__ == "__main__":
    main()
