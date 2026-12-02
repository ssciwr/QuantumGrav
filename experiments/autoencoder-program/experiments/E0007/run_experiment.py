"""E0007 matched-budget continuation with standard eligible link NLL."""

import argparse
import csv
import hashlib
import importlib.metadata
import importlib.util
import platform
import sys
import time
from pathlib import Path
from statistics import median

import torch
import yaml

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parents[3]
PLAN_SHA = "761c6a9acc76ca7ddf0b2c74dd151489803cf526df6b5ee5debacd8c7a088aff"
LAUNCH_HEAD = "383983421f40f2b5e8e6f463e4d7d2511620245f"
ARCHIVE_SHAS = {
    "B0000": "542ab36f524cd1fb6c9e522b903159f08bf0e2a17653dee626ea502f4cc7d036",
    "E0003": "a1536c0670621101aea737ff174fe668c7660253298b454a4a71e7ce7f18e137",
    "E0004": "498944ed176386588d01c7936422f4c92860f898fc50c86edcfd29cee40693f2",
    "E0006": "265b2882ff2eef0cab34fcb2da17687a0a425f012e01a3f01b876baba07d620b",
}
CHECKPOINTS = {
    "E0003": {
        7: "9ef4bcaab98c2f5f83949f455f859d6035c3e73868342227d48a654e1a57d54c",
        17: "e0e3db9f9265fe3ca2826da6a1a55d2f126843caa44cd35def24c82dd08f9cd1",
    },
    "E0004": {
        7: "709b2daf19a11488599155ec24b219dad6351f89ee9b2662b0e94f5ff4851842",
        17: "dd56525b1729f7f2063540f08ecd780b015bd14a803854804f72dca5b08d9d99",
    },
    "E0006": {
        7: "95a43562ef69bbf80059c0edd7d2c986bfd7c80b5a684bc328750b1f033b2f0c",
        17: "a96051a7509415beebd91d94c3437b7ca27c0cc906aa61c1199c3bb91221a773",
    },
}
LOCKED = {"E0004": {7: 0.40, 17: 0.45}, "E0006": {7: 0.41, 17: 0.43}}
E0003_SOURCE_SHA = "cac934edfc2ab8c5e88cece0a0c52366cff7ec983f23e18cc16ca692a4e8eab6"


def load_e0003():
    path = HERE.parent / "E0003/run_experiment.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == E0003_SOURCE_SHA
    spec = importlib.util.spec_from_file_location("e0003_runner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-checkout", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve(strict=True)
    e0003 = load_e0003()
    e0002 = e0003.load_e0002()
    baseline = e0003.load_baseline()
    digest, read, encode = e0003.digest, e0003.read, e0003.encode
    assert e0003.BASELINE_SHA == "441ad04bfb6b9162b64876d52d3039d38bdbc703e5493f478f63fb914b614e2a"
    assert baseline.SPLIT_SHA == "6086f256266f92282f5d50e0fd09082d5052a8f0f15f2cd5f88d84bac9e64cc5"
    assert (baseline.BOOTSTRAP_SEED, baseline.RESAMPLES) == (20261202, 10000)
    assert (e0002.EPOCHS, e0002.BATCH, e0002.LEARNING_RATE, e0002.CLIP) == (60, 32, 0.001, 10)
    batch_size = e0002.BATCH
    assert digest(HERE / "plan.md") == PLAN_SHA
    archives = {name: output.parents[1] / name / "attempt-01" for name in ARCHIVE_SHAS}
    manifests = {}
    files = {}
    for name, root in archives.items():
        path = root / "artifact-manifest.json"
        assert digest(path) == ARCHIVE_SHAS[name]
        manifests[name] = read(path)
        files[name] = {item["path"]: item for item in manifests[name]["artifacts"]}

    def verified_file(archive, relative):
        path = archives[archive] / relative
        item = files[archive][str(relative)]
        assert path.stat().st_size == item["size_bytes"]
        assert digest(path) == item["sha256"]
        return path

    historical = args.main_checkout / "analysis/atom_tables/autoencoder"
    sys.path.insert(0, str(historical))
    from evaluate_decoding import metrics, pack, rollout
    from test_parent_scorer import NonlinearScorer, cache_likelihood, collate, link_nll, select_threshold
    from train import AtomAutoencoder, get_loader, initialize, prepare, verify_nll
    import QuantumGrav.models.autoregressive_decoder as decoder

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert digest(Path(decoder.__file__)) == baseline.DECODER_SHA == (
        "6a7163ac8a67addab4b3be40f216f6402eb65a4dfb4fd8f7f0603b6be4f10abf")
    historical_source = baseline.module_digests(args.main_checkout, Path("analysis"))
    archived_provenance = read(verified_file("B0000", "results/manifest.json"))
    assert historical_source == archived_provenance["historical_source_sha256"]
    pilot = AUDIT / "experiments/minkowski64-pilot"
    folds, cohort = baseline.read_pilot(pilot)
    cohort_sha = digest(verified_file("B0000", "results/cohort.json"))
    assert cohort == read(archives["B0000"] / "results/cohort.json")
    for archive in CHECKPOINTS:
        assert digest(verified_file(archive, "cohort.json")) == cohort_sha
    assert {fold: len(rows) for fold, rows in cohort.items()} == {"train": 384, "validation": 64}
    # Each source group is represented exactly once, so graph resampling is group resampling.
    assert len({row["source_group"] for rows in cohort.values() for row in rows}) == 448
    baseline.write(output / "cohort.json", cohort)
    prepared = {fold: prepare(cover) for fold, cover in folds.items()}
    train, dev = prepared["train"], prepared["validation"]
    target = dev[-2]
    recipients = torch.arange(len(target))
    donors = recipients.roll(1)
    assert (donors != recipients).all() and len(donors.unique()) == len(recipients)
    altered = target[donors]
    assert not torch.equal(target, altered)
    settings = manifests["E0003"]["input_provenance"]["settings"]
    assert settings["omitted_negative_coefficients"]["control"] == 0
    assert settings["trainable_in_both_continuations"] == ["first", "second", "query", "key", "mlp"]
    assert settings["threshold_grid"] == [n / 100 for n in range(1, 100)]
    provenance = {
        "experiment": "E0007", "science_base": "e84131eea1c85936a4191f274294661de53cfee0",
        "launch_head": LAUNCH_HEAD, "plan_sha256": PLAN_SHA,
        "archive_manifest_sha256": ARCHIVE_SHAS,
        "archive_manifests": {name: str(root / "artifact-manifest.json") for name, root in archives.items()},
        "baseline_runner_sha256": e0003.BASELINE_SHA, "E0002_fitter_sha256": e0003.E0002_SHA,
        "E0003_runner_sha256": E0003_SOURCE_SHA, "historical_source_sha256": historical_source,
        "decoder_sha256": baseline.DECODER_SHA, "split_sha256": baseline.SPLIT_SHA,
        "cohort_sha256": cohort_sha, "folds_and_counts": baseline.FOLDS,
        "pilot_metadata_sha256": {name: digest(pilot / name) for name in
                                  ("split.json", "seeds.json", "generate.jl", "generation-provenance.txt")},
        "links_bin_sha256_recorded_in_generator_provenance": baseline.LINKS_SHA,
        "python": sys.version, "python_executable": sys.executable, "platform": platform.platform(),
        "packages": {name: importlib.metadata.version(name) for name in
                     ("torch", "torch-geometric", "numpy", "PyYAML", "zarr", "jsonschema")},
        "experiment_source_sha256": {name: digest(HERE / name) for name in
                                     ("plan.md", "run_experiment.py", "run_attempt.sh", "seal.py")},
        "settings": {
            "blocks": 2, "epochs_per_block": e0002.EPOCHS, "batch_size": batch_size,
            "optimizer": "fresh Adam", "learning_rate": e0002.LEARNING_RATE,
            "clip_norm": e0002.CLIP, "trainable": settings["trainable_in_both_continuations"],
            "objective": "standard eligible link NLL", "birth_gap_input": False,
            "checkpoint_rule": settings["checkpoint_rule"], "threshold_rule": settings["threshold_rule"],
            "threshold_grid": settings["threshold_grid"], "threshold_comparison": "strict >",
            "device": "cpu", "threads": 1, "interop_threads": 1, "deterministic": True,
            "code_shape_per_graph": [64, 16], "code_dtype": "float32",
        },
        "inputs": {},
    }
    summary = {"seeds": {}}
    differences = {name: [] for name in ("block2_minus_E0006", "block1_minus_E0004",
                                          "block2_matched_minus_shuffled", "block1_matched_minus_shuffled")}
    started = time.perf_counter()
    for seed in (7, 17):
        seed_key = str(seed)
        seed_dir = output / seed_key
        seed_dir.mkdir()
        rows = [{"sample_id": row["sample_id"], "donor_id": cohort["validation"][donors[i]]["sample_id"]}
                for i, row in enumerate(cohort["validation"])]
        locked_arms = {}
        for archive in CHECKPOINTS:
            arm = "control" if archive == "E0003" else "candidate"
            path = verified_file(archive, f"{seed}/{arm}/checkpoint.pt")
            locked_summary = read(verified_file(archive, "summary.json"))["seeds"][seed_key]["arms"][arm]
            assert digest(path) == CHECKPOINTS[archive][seed] == locked_summary["checkpoint_sha256"]
            locked_arms[archive] = {**locked_summary, "checkpoint": str(path)}
            if archive == "E0003":
                continue
            assert locked_summary["threshold"] == LOCKED[archive][seed]
            archived_rows = read(verified_file(archive, f"{seed}/per_graph.json"))
            assert [(r["sample_id"], r["donor_id"]) for r in archived_rows] == [
                (r["sample_id"], r["donor_id"]) for r in rows]
            prediction = torch.load(verified_file(archive, f"{seed}/candidate/matched_cover.pt"),
                                    weights_only=True, map_location="cpu")
            scores = metrics(prediction.unsqueeze(1), target)
            valid = baseline.valid_cover(prediction)
            assert valid.all()
            for metric, value in pack(scores).items():
                assert value == locked_summary["conditions"]["matched"][metric], (archive, metric)
            for i, row in enumerate(rows):
                matched = archived_rows[i][arm]["matched"]
                assert all(matched[metric] == values[i, 0].item() for metric, values in scores.items())
                assert matched["valid_ordered_cover"] == valid[i].item()
                row[archive] = {"matched": matched}

        source_fit = locked_arms["E0003"]
        source_checkpoint = torch.load(source_fit["checkpoint"], weights_only=True, map_location="cpu")
        assert source_checkpoint["epoch"] == source_fit["epoch"]
        source_reference = manifests["E0003"]["input_provenance"]["inputs"][seed_key]
        config = verified_file("B0000", f"results/{seed}/decoder.yaml")
        config_sha = digest(config)
        original_yaml = historical / "results" / seed_key / "decoder.yaml"
        assert config_sha == digest(original_yaml) == source_reference["decoder_yaml_sha256"]
        assert config_sha == archived_provenance["runs"][seed_key]["historical_input_sha256"][
            str(original_yaml.relative_to(args.main_checkout))]
        parsed = yaml.load(config.read_text(), Loader=get_loader())["decoder"]
        assert parsed["parent_birth_position"] and parsed["parent_step_context"]
        frozen_relative = Path(source_reference["frozen_reference"]).relative_to(archives["B0000"])
        frozen_path = verified_file("B0000", frozen_relative)
        frozen_sha = digest(frozen_path)
        assert frozen_sha == source_reference["frozen_reference_sha256"]
        frozen_state = torch.load(frozen_path, weights_only=True, map_location="cpu")["model"]
        torch.manual_seed(seed)

        def create_model():
            base, latent, _ = initialize(parsed, seed, baseline.ATOMS)
            return NonlinearScorer(AtomAutoencoder(base, latent, 48, birth_only=False)).eval()

        def restore(checkpoint):
            model = create_model()
            state = checkpoint["model"]
            model.load_state_dict(state)
            assert set(model.state_dict()) == set(state) == set(frozen_state)
            for name, actual in model.state_dict().items():
                assert torch.equal(actual, state[name]), name
                if not name.startswith(e0002.HEAD + e0002.ENCODER):
                    assert torch.equal(actual, frozen_state[name]), name
            assert not any("birth_gap" in name for name in state)
            return model

        model = restore(source_checkpoint)
        with torch.no_grad():
            source_prediction = rollout(model, model.residual(encode(model, dev)), source_fit["threshold"])
            stored_prediction = torch.load(verified_file("E0003", f"{seed}/control/matched_cover.pt"),
                                           weights_only=True, map_location="cpu")
            assert torch.equal(source_prediction, stored_prediction)
        reference_trace = None
        for archive, arm in (("E0003", "control"), ("E0004", "candidate"), ("E0006", "candidate")):
            trace = read(verified_file(archive, f"{seed}/executed_update_order.json"))[arm]
            assert len(trace) == locked_arms[archive]["optimizer_steps"] == 720
            if reference_trace is None:
                reference_trace = trace
            assert trace == reference_trace
        inputs = provenance["inputs"][seed_key] = {
            "locked": {archive: {key: result[key] for key in ("checkpoint", "checkpoint_sha256",
                                                                "epoch", "threshold")}
                       for archive, result in locked_arms.items()},
            "frozen_reference": str(frozen_path), "frozen_reference_sha256": frozen_sha,
            "decoder_yaml": str(config), "decoder_yaml_sha256": config_sha, "blocks": {},
        }
        baseline.write(output / "provenance.json", provenance)
        seed_summary = {"arms": locked_arms, "checks": {
            "cohort_and_ordered_fingerprints_equal_B0000": True,
            "locked_E0004_and_E0006_archived_matched_scores_recomputed": True,
            "E0003_source_matched_prediction_replay_exact": True,
            "update_order_equal_E0003_E0004_E0006": True,
        }}
        traces = {}
        standard_epochs = [source_checkpoint["epoch"]]
        comparison_epochs = [
            manifests["E0004"]["input_provenance"]["inputs"][seed_key]["source_epoch"],
            locked_arms["E0004"]["epoch"], locked_arms["E0006"]["epoch"],
        ]
        e0004_source = manifests["E0006"]["input_provenance"]["inputs"][seed_key]
        assert e0004_source["source_epoch"] == comparison_epochs[1]
        assert e0004_source["source_checkpoint_sha256"] == CHECKPOINTS["E0004"][seed]
        checkpoint = source_checkpoint
        start_sha = CHECKPOINTS["E0003"][seed]
        start_path = Path(source_fit["checkpoint"])
        unused_code = torch.empty(0)
        for block, reference in ((1, "E0004"), (2, "E0006")):
            name = f"block{block}"
            directory = seed_dir / name
            directory.mkdir()
            assert digest(start_path) == start_sha
            model = restore(checkpoint)
            cache = {}
            for fold, data in prepared.items():
                entries = cache_likelihood(model, data, encode(model, data), batch_size)
                # Retain only the indices, frozen logits, and targets used by eligible NLL.
                cache[fold] = [(unused_code, *entry[1:]) for entry in entries]
            inputs["blocks"][name] = {
                "start_checkpoint": str(start_path), "start_checkpoint_sha256": start_sha,
                "start_epoch": checkpoint["epoch"], "cache_storage": "in-memory",
                "cache_keys": {
                    fold: {"source_checkpoint_sha256": start_sha, "split_sha256": baseline.SPLIT_SHA,
                           "ordered_cohort_sha256": cohort_sha, "decoder_yaml_sha256": config_sha,
                           "decoder_sha256": baseline.DECODER_SHA, "fold": fold, "graph_count": len(data[0])}
                    for fold, data in prepared.items()
                },
                "free_rollout_access_to_cache": False,
            }

            def cached_nll(fold, indices, codes):
                _, *components = collate(cache[fold], indices.tolist())
                return link_nll(model, (codes, *components))

            def train_batch(fitting_model, indices, joint):
                assert joint and fitting_model is model
                codes = model.encode(*(part[indices] for part in train[:3]))
                assert codes.shape == (len(indices), 64, 16) and codes.dtype == torch.float32
                assert not torch.is_grad_enabled() or codes.requires_grad
                return cached_nll("train", indices, codes)

            def validation_loss(fitting_model, joint):
                assert joint and fitting_model is model
                return cached_nll("validation", recipients, encode(model, dev))

            @torch.no_grad()
            def verify_cached():
                checks = {}
                dev_nll = None
                for fold, data in prepared.items():
                    errors = []
                    indices = torch.arange(len(data[0]))
                    slices = (indices,) if fold == "validation" else indices.split(batch_size)
                    for batch in slices:
                        codes = encode(model, tuple(value[batch] for value in data))
                        actual = cached_nll(fold, batch, codes)
                        expected = model.nll(model.residual(codes), data[-2][batch], data[-1][batch])
                        torch.testing.assert_close(actual, expected)
                        errors.append((actual - expected).abs().max().item())
                    checks[fold] = max(errors)
                    if fold == "validation":
                        dev_nll = actual
                    verify_nll(model, data)
                return checks, dev_nll

            initial_checks, initial_nll = verify_cached()
            assert initial_nll.mean().item() == checkpoint["validation_nll"]
            print(f"Seed {seed} fitting {name} from {start_sha}", flush=True)
            result, traces[name] = e0002.fit(
                model, "joint", seed, train_batch, validation_loss, directory, checkpoint["model"])
            assert traces[name] == reference_trace and result["optimizer_steps"] == 720
            with (directory / "learning_curve.csv").open() as stream:
                epochs = list(csv.DictReader(stream))
            assert len(epochs) == 61
            assert float(epochs[0]["mean_validation_nll"]) == checkpoint["validation_nll"]
            earliest = min(epochs, key=lambda row: float(row["mean_validation_nll"]))
            assert int(earliest["epoch"]) == result["epoch"]
            standard_epochs.append(result["epoch"])
            chosen_checks, selected_nll = verify_cached()
            assert selected_nll.mean().item() == result["validation_nll"]
            start_path = Path(result["checkpoint"])
            start_sha = result["checkpoint_sha256"]
            assert digest(start_path) == start_sha
            checkpoint = torch.load(start_path, weights_only=True, map_location="cpu")
            reloaded = restore(checkpoint).requires_grad_(False)
            model.eval().requires_grad_(False)
            with torch.no_grad():
                codes = encode(model, dev)
                reload_codes = encode(reloaded, dev)
                assert torch.equal(codes, reload_codes)
                selection = select_threshold(model, codes, target, directory)
                threshold = selection["threshold"]
                result.update(selection)
                result.update({
                    "initial_cached_vs_original_nll_max_abs": initial_checks,
                    "selected_cached_vs_original_nll_max_abs": chosen_checks,
                    "historical_sequential_nll_verified_at_initial_and_selected": True,
                    "fresh_model_reload_predictions_exact": True, "conditions": {},
                    "budget": {
                        "planned_steps_since_E0002_each_path": (block + 1) * 720,
                        "standard_selected_epochs_since_E0002": standard_epochs[:],
                        "reference_selected_epochs_since_E0002": comparison_epochs[:block + 1],
                        "standard_effective_updates": sum(standard_epochs) * 12,
                        "reference_effective_updates": sum(comparison_epochs[:block + 1]) * 12,
                    },
                })
                for condition, indices in (("matched", recipients), ("shuffled", donors)):
                    residual = model.residual(codes[indices])

                    def score_targets(scoring_targets):
                        cover = rollout(model, residual, threshold)
                        return cover, metrics(cover.unsqueeze(1), scoring_targets)

                    predicted, scores = score_targets(target)
                    regenerated, rescored = score_targets(altered)
                    assert torch.equal(predicted, regenerated)
                    assert not torch.equal(scores["f1"], rescored["f1"])
                    assert torch.equal(predicted, rollout(reloaded, reloaded.residual(reload_codes[indices]),
                                                          threshold))
                    valid = baseline.valid_cover(predicted)
                    assert valid.all()
                    nll = model.nll(residual, *dev[-2:])
                    if condition == "matched":
                        torch.testing.assert_close(nll, selected_nll)
                        assert pack(scores)["f1"] == selection["validation_free_f1"]
                    result["conditions"][condition] = {
                        **pack(scores), "mean_teacher_forced_link_nll": nll.double().mean().item(),
                        "valid_ordered_covers": int(valid.sum()), "target_perturbation_predictions_exact": True,
                    }
                    torch.save(predicted, directory / f"{condition}_cover.pt")
                    for i, row in enumerate(rows):
                        row.setdefault(name, {})[condition] = {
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
                result["warmed_inference_seconds"] = timings
                result["median_warmed_inference_seconds"] = median(timings)
            seed_summary["arms"][name] = result
            differences[f"{name}_minus_{reference}"].append([
                row[name]["matched"]["f1"] - row[reference]["matched"]["f1"] for row in rows])
            differences[f"{name}_matched_minus_shuffled"].append([
                row[name]["matched"]["f1"] - row[name]["shuffled"]["f1"] for row in rows])
            print(f"Seed {seed} {name} epoch {result['epoch']} cutoff {threshold:.2f} "
                  f"matched F1 {result['conditions']['matched']['f1']:.10f}", flush=True)
        baseline.write(seed_dir / "executed_update_order.json", traces)
        baseline.write(seed_dir / "per_graph.json", rows)
        summary["seeds"][seed_key] = seed_summary
        baseline.write(output / "provenance.json", provenance)
        baseline.write(output / "summary.json", summary)
    summary["paired"] = {name: baseline.bootstrap(deltas) for name, deltas in differences.items()}
    primary = summary["paired"]["block2_minus_E0006"]
    summary["qualifies"] = (primary["mean_delta"] >= 0.005 and min(primary["seed_deltas"].values()) > 0
                            and primary["interval_95"][0] > 0)
    summary["evaluation_and_fitting_seconds"] = time.perf_counter() - started
    baseline.write(output / "summary.json", summary)


if __name__ == "__main__":
    main()
