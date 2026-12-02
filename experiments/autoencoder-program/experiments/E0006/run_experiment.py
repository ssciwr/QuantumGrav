"""E0006 paired continuation of the locked E0004 birth-gap model."""

import argparse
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
E0004 = HERE.parent / "E0004/run_experiment.py"
E0004_SHA = "92412970b036e952477536427799ee6d360390f210662ab51da75ba55976215e"
E0004_ARCHIVE_SHA = "498944ed176386588d01c7936422f4c92860f898fc50c86edcfd29cee40693f2"
PLAN_SHA = "e0fabf21e2b1943f84edd0c0d6d1bca074e97ca080ab6aed89abb3cb41482592"
LAUNCH_HEAD = "85d9af1647aef33529c36a2f02133585ccab87c3"
CHECKPOINTS = {
    7: "709b2daf19a11488599155ec24b219dad6351f89ee9b2662b0e94f5ff4851842",
    17: "dd56525b1729f7f2063540f08ecd780b015bd14a803854804f72dca5b08d9d99",
}
REPLAY = {7: (0.40, 0.7994411644), 17: (0.45, 0.7953585116)}
COEFFICIENT = 0.25


def load_e0004():
    assert hashlib.sha256(E0004.read_bytes()).hexdigest() == E0004_SHA
    spec = importlib.util.spec_from_file_location("e0004_runner", E0004)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-checkout", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    e0004 = load_e0004()
    e0003 = e0004.load_e0003()
    digest, read, encode = e0003.digest, e0003.read, e0003.encode
    output = args.output.resolve(strict=True)
    b0000 = output.parents[1] / "B0000/attempt-01"
    archive_results = b0000 / "results"
    archive_manifest = b0000 / "artifact-manifest.json"
    assert digest(archive_manifest) == e0003.ARCHIVE_SHA
    archived_files = {item["path"]: item for item in read(archive_manifest)["artifacts"]}

    def verify_archive_input(path):
        item = archived_files[str(path.relative_to(b0000))]
        assert path.stat().st_size == item["size_bytes"]
        assert digest(path) == item["sha256"]
        return item["sha256"]

    e0002 = e0003.load_e0002()
    BATCH = e0002.BATCH
    assert (e0002.EPOCHS, BATCH, e0002.LEARNING_RATE, e0002.CLIP) == (60, 32, 0.001, 10)
    assert digest(HERE / "plan.md") == PLAN_SHA
    incumbent_root = output.parents[1] / "E0004/attempt-01"
    incumbent_manifest = incumbent_root / "artifact-manifest.json"
    assert digest(incumbent_manifest) == E0004_ARCHIVE_SHA
    incumbent_archive = read(incumbent_manifest)
    incumbent_files = {item["path"]: item for item in incumbent_archive["artifacts"]}
    incumbent_provenance = incumbent_archive["input_provenance"]

    historical = args.main_checkout / "analysis/atom_tables/autoencoder"
    sys.path.insert(0, str(historical))
    from evaluate_decoding import metrics, pack, rollout
    from test_parent_scorer import NonlinearScorer, cache_likelihood, collate, link_nll, select_threshold
    from train import AtomAutoencoder, get_loader, initialize, prepare, verify_nll
    import QuantumGrav.models.autoregressive_decoder as decoder

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    baseline = e0003.load_baseline()
    assert baseline.SPLIT_SHA == "6086f256266f92282f5d50e0fd09082d5052a8f0f15f2cd5f88d84bac9e64cc5"
    assert digest(Path(decoder.__file__)) == baseline.DECODER_SHA
    assert (baseline.BOOTSTRAP_SEED, baseline.RESAMPLES) == (20261202, 10000)
    cohort_sha = verify_archive_input(archive_results / "cohort.json")
    archive_provenance_sha = verify_archive_input(archive_results / "manifest.json")
    archived_provenance = read(archive_results / "manifest.json")
    historical_source = baseline.module_digests(args.main_checkout, Path("analysis"))
    assert historical_source == archived_provenance["historical_source_sha256"]
    pilot = AUDIT / "experiments/minkowski64-pilot"
    folds, cohort = baseline.read_pilot(pilot)
    assert cohort == read(archive_results / "cohort.json")
    prepared = {fold: prepare(cover) for fold, cover in folds.items()}
    train = prepared["train"]
    ordered, omitted = e0003.omitted_pairs(*train[-2:])
    assert len(prepared["validation"][0]) == 64 and len(train[0]) == 384
    assert int(omitted.sum()) == incumbent_provenance["train_omitted_negatives"]
    incumbent_cohort = incumbent_root / "cohort.json"
    assert digest(incumbent_cohort) == incumbent_files["cohort.json"]["sha256"] == cohort_sha
    baseline.write(output / "cohort.json", cohort)
    settings = {
        "epochs": e0002.EPOCHS, "batch_size": BATCH, "learning_rate": e0002.LEARNING_RATE,
        "gradient_clip_norm": e0002.CLIP, "optimizer": "fresh Adam",
        "trainable_in_candidate": ["first", "second", "query", "key", "mlp"],
        "omitted_negative_coefficient": COEFFICIENT,
        "candidate_architecture": {
            "factory": "birth_gap_scorer(NonlinearScorer)",
            "source": "AtomAutoencoder(base, latent, 48, birth_only=False)",
            "base_and_latent": "initialize(parsed_decoder_yaml, seed, 64)",
            "parameter": e0004.GAP_PARAMETER, "shape": [32], "initialization": "locked E0004 weights",
            "gap": "log1p(child birth index - parent birth index) / log(announced atom count)",
            "insertion": "added to first affine preactivation before tanh",
        },
        "checkpoint_rule": "earliest minimum full development mean summed link NLL, including epoch 0",
        "threshold_rule": "lowest maximizer of development mean free F1 on grid",
        "threshold_grid": [n / 100 for n in range(1, 100)],
        "device": "cpu", "threads": 1, "interop_threads": 1, "deterministic": True,
        "code_shape_per_graph": [64, 16], "code_dtype": "float32",
    }
    provenance = {
        "experiment": "E0006", "base_commit": "92ca208c9a8859bd46b9855b29a1d7bd16218c3b",
        "launch_head": LAUNCH_HEAD, "plan_sha256": PLAN_SHA,
        "E0002_runner_sha256": e0003.E0002_SHA,
        "E0003_runner_sha256": e0004.E0003_SHA,
        "E0004_runner_sha256": E0004_SHA,
        "E0004_archive_manifest_sha256": E0004_ARCHIVE_SHA,
        "E0004_archive_manifest": str(incumbent_manifest),
        "train_omitted_negatives": int(omitted.sum()),
        "python": sys.version, "python_executable": sys.executable, "platform": platform.platform(),
        "packages": {name: importlib.metadata.version(name) for name in
                     ("torch", "torch-geometric", "numpy", "PyYAML", "zarr", "jsonschema")},
        "B0000_archive_manifest": str(archive_manifest), "B0000_archive_manifest_sha256": e0003.ARCHIVE_SHA,
        "B0000_provenance_sha256": archive_provenance_sha, "B0000_cohort_sha256": cohort_sha,
        "split_sha256": baseline.SPLIT_SHA,
        "pilot_metadata_sha256": {name: baseline.digest(pilot / name) for name in
                                  ("split.json", "seeds.json", "generate.jl", "generation-provenance.txt")},
        "cohort": "B0000 restricted reader and exact archived cohort equality",
        "links_bin_sha256_recorded_in_generator_provenance": baseline.LINKS_SHA,
        "baseline_run_sha256": e0003.BASELINE_SHA,
        "historical_source_sha256": historical_source,
        "audit_source_sha256": baseline.module_digests(AUDIT, Path("QuantumGravPy/src")),
        "experiment_source_sha256": {name: digest(HERE / name) for name in
                                     ("plan.md", "run_experiment.py", "run_attempt.sh", "seal.py")},
        "settings": settings, "inputs": {},
    }
    previous_settings = incumbent_provenance["settings"]
    for field in ("epochs", "batch_size", "learning_rate", "gradient_clip_norm", "optimizer",
                  "threshold_grid", "device", "threads", "interop_threads", "deterministic",
                  "code_shape_per_graph", "code_dtype"):
        assert settings[field] == previous_settings[field], field
    assert COEFFICIENT == previous_settings["omitted_negative_coefficients"]["candidate"]
    assert settings["trainable_in_candidate"] == previous_settings["trainable_in_both_continuations"]
    assert provenance["audit_source_sha256"] == incumbent_provenance["audit_source_sha256"]
    baseline.write(output / "provenance.json", provenance)
    dev = prepared["validation"]
    target = dev[-2]
    recipients = torch.arange(len(target))
    donors = recipients.roll(1)
    assert (donors != recipients).all() and len(donors.unique()) == len(recipients)
    altered = target[donors]
    assert not torch.equal(target, altered)
    contrasts = {
        "candidate_minus_E0004": (("candidate", "matched"), ("E0004", "matched")),
        **{f"{arm}_matched_minus_shuffled": ((arm, "matched"), (arm, "shuffled"))
           for arm in ("E0004", "candidate")},
    }
    differences = {name: [] for name in contrasts}
    summary = {"seeds": {}}
    started = time.perf_counter()
    candidate_type = e0004.birth_gap_scorer(NonlinearScorer)
    for seed, checkpoint_sha in CHECKPOINTS.items():
        seed_dir = output / str(seed)
        seed_dir.mkdir()
        original = archive_results / str(seed)
        config = original / "decoder.yaml"
        relative = f"{seed}/candidate/checkpoint.pt"
        source_path = incumbent_root / relative
        assert incumbent_files[relative]["size_bytes"] == source_path.stat().st_size
        assert incumbent_files[relative]["sha256"] == digest(source_path) == checkpoint_sha
        config_sha = verify_archive_input(config)
        reference = incumbent_provenance["inputs"][str(seed)]
        assert reference["decoder_yaml_sha256"] == config_sha
        frozen_reference = Path(reference["frozen_reference"])
        assert verify_archive_input(frozen_reference) == reference["frozen_reference_sha256"]
        original_yaml = historical / "results" / str(seed) / "decoder.yaml"
        assert config_sha == digest(original_yaml)
        assert config_sha == archived_provenance["runs"][str(seed)]["historical_input_sha256"][
            str(original_yaml.relative_to(args.main_checkout))]
        parsed = yaml.load(config.read_text(), Loader=get_loader())["decoder"]
        assert parsed["parent_birth_position"] and parsed["parent_step_context"]
        torch.manual_seed(seed)
        base, latent, _ = initialize(parsed, seed, baseline.ATOMS)

        def create_model():
            return candidate_type(AtomAutoencoder(base, latent, 48, birth_only=False))

        incumbent = create_model()
        checkpoint = torch.load(source_path, weights_only=True, map_location="cpu")
        source_state = checkpoint["model"]
        incumbent.load_state_dict(source_state)
        incumbent.eval().requires_grad_(False)
        frozen_state = torch.load(frozen_reference, weights_only=True, map_location="cpu")["model"]
        for name, value in source_state.items():
            if not name.startswith(e0002.HEAD + e0002.ENCODER):
                assert torch.equal(value, frozen_state[name]), name
        candidate = create_model().eval()
        candidate.load_state_dict(source_state)
        models = {"E0004": incumbent, "candidate": candidate}
        assert set(candidate.state_dict()) == set(source_state)
        assert all(torch.equal(value, candidate.state_dict()[name])
                   for name, value in source_state.items())
        assert candidate.mlp.birth_gap_weight.shape == (32,)
        source_epoch = checkpoint["epoch"]
        locked_threshold, locked_f1 = REPLAY[seed]
        initial_codes = {fold: encode(incumbent, data) for fold, data in prepared.items()}
        cache = {fold: cache_likelihood(incumbent, data, initial_codes[fold], BATCH)
                 for fold, data in prepared.items()}
        all_pair_cache = cache_likelihood(
            incumbent, (*train[:-1], ordered), initial_codes["train"], BATCH)
        omitted_cache = []
        for graph, (codes, parents, children, logits, targets) in enumerate(all_pair_cache):
            keep = omitted[graph, parents, children]
            assert keep.sum() == omitted[graph].sum()
            assert not targets[keep].any()
            omitted_cache.append((codes, parents[keep], children[keep], logits[keep], targets[keep]))
        provenance["inputs"][str(seed)] = {
            "source_checkpoint": str(source_path), "source_checkpoint_sha256": checkpoint_sha,
            "source_epoch": source_epoch, "locked_threshold": locked_threshold,
            "locked_development_f1": locked_f1, "frozen_reference_sha256": reference["frozen_reference_sha256"],
            "frozen_reference": str(frozen_reference), "frozen_state_exact": True, "decoder_yaml": str(config), "decoder_yaml_sha256": config_sha,
            "teacher_forced_cache": {
                "storage": "in-memory per seed",
                "cache_key": {
                    "source_checkpoint_sha256": checkpoint_sha, "split_sha256": baseline.SPLIT_SHA,
                    "ordered_cohort_sha256": cohort_sha, "decoder_yaml_sha256": config_sha,
                    "decoder_sha256": baseline.DECODER_SHA, "historical_source_sha256": historical_source,
                    "runner_sha256": provenance["experiment_source_sha256"]["run_experiment.py"],
                },
                "folds_and_counts": baseline.FOLDS, "all_pairs_and_omitted_cache_fold": "train",
                "free_rollout_access": False,
            },
        }
        baseline.write(output / "provenance.json", provenance)
        validation_batch = collate(cache["validation"], list(range(len(target))))

        def train_batch(model, indices, _joint):
            codes = model.encode(*(part[indices] for part in train[:3]))
            assert codes.shape == (len(indices), 64, 16) and codes.dtype == torch.float32
            assert not torch.is_grad_enabled() or codes.requires_grad
            idx = indices.tolist()
            loss = link_nll(model, (codes, *collate(cache["train"], idx)[1:]))
            negatives = collate(omitted_cache, idx)
            assert not negatives[-1].any()
            return loss + COEFFICIENT * link_nll(model, (codes, *negatives[1:]))

        def validation_loss(model, _joint):
            return link_nll(model, (encode(model, dev), *validation_batch[1:]))

        @torch.no_grad()
        def verify_cached(model):
            check = {}
            nlls = {}
            diagnostics = (
                ("train_eligible", train, train[-1], cache["train"]),
                ("dev_eligible", dev, dev[-1], cache["validation"]),
                ("train_all_pairs", train, ordered, all_pair_cache),
                ("train_omitted_negatives", train, omitted, omitted_cache),
            )
            for name, data, mask, entries in diagnostics:
                errors = []
                losses = []
                indices = torch.arange(len(data[0]))
                batches = (indices,) if data is dev else indices.split(BATCH)
                for batch in batches:
                    codes = encode(model, tuple(value[batch] for value in data))
                    cached = collate(entries, batch.tolist())
                    likelihood = link_nll(model, (codes, *cached[1:]))
                    original = model.nll(model.residual(codes), data[-2][batch], mask[batch])
                    torch.testing.assert_close(likelihood, original)
                    errors.append((likelihood - original).abs().max().item())
                    losses.append(likelihood)
                check[name] = max(errors)
                nlls[name] = torch.cat(losses)
            return check, nlls

        with torch.no_grad():
            initial_residual = incumbent.residual(initial_codes["validation"])
            prediction = rollout(incumbent, initial_residual, locked_threshold)
            assert abs(pack(metrics(prediction.unsqueeze(1), target))["f1"] - locked_f1) <= 1e-6
            initial_checks, initial_nll = verify_cached(incumbent)
            assert initial_nll["dev_eligible"].mean().item() == checkpoint["validation_nll"]
            assert torch.equal(encode(candidate, dev), initial_codes["validation"])
            for indices in torch.arange(len(train[0])).split(BATCH):
                codes = encode(candidate, tuple(value[indices] for value in train))
                original_codes = initial_codes["train"][indices]
                assert torch.equal(codes, original_codes)
                assert torch.equal(candidate.residual(codes), incumbent.residual(original_codes))
                expected = (initial_nll["train_eligible"][indices]
                            + COEFFICIENT * initial_nll["train_omitted_negatives"][indices])
                torch.testing.assert_close(train_batch(candidate, indices, True), expected, rtol=0, atol=0)
            assert torch.equal(validation_loss(candidate, True), initial_nll["dev_eligible"])
            residual = candidate.residual(encode(candidate, dev))
            assert torch.equal(initial_residual, residual)
            assert torch.equal(prediction, rollout(candidate, residual, locked_threshold))
        fit_results = {"E0004": {"epoch": source_epoch, "fit_seconds": 0.0, "optimizer_steps": 0,
                                  "validation_nll": checkpoint["validation_nll"],
                                  "checkpoint": str(source_path), "checkpoint_sha256": checkpoint_sha}}
        directory = seed_dir / "candidate"
        directory.mkdir()
        print(f"Seed {seed} continuing E0004 with omitted-negative weight {COEFFICIENT}", flush=True)
        fit_results["candidate"], trace = e0002.fit(
            candidate, "joint", seed, train_batch, validation_loss, directory, source_state)
        assert fit_results["candidate"]["optimizer_steps"] == 720
        update_reference = incumbent_root / str(seed) / "executed_update_order.json"
        expected_trace = incumbent_files[str(update_reference.relative_to(incumbent_root))]
        assert update_reference.stat().st_size == expected_trace["size_bytes"]
        assert digest(update_reference) == expected_trace["sha256"]
        assert trace == read(update_reference)["candidate"]
        baseline.write(seed_dir / "executed_update_order.json", {"candidate": trace})
        seed_summary = {"arms": {}, "checks": {
            "initial_state_loss_residual_and_prediction_exact": True,
            "update_order_matches_E0004": True,
            "fixed_base_and_global_latent": True,
            "initial_cached_vs_original_nll_max_abs": initial_checks,
            "initial_objective_equals_registered_formula_all_train_graphs": True,
            "omitted_mask_exact_strict_ancestors_of_cover_parents": True,
            "cohort_equal_to_B0000": True, "identical_recipient_ids_order": True,
        }}
        rows = [{"sample_id": row["sample_id"], "donor_id": cohort["validation"][donors[i]]["sample_id"]}
                for i, row in enumerate(cohort["validation"])]
        with torch.no_grad():
            for arm, model in models.items():
                model.eval().requires_grad_(False)
                if arm == "E0004":
                    assert all(torch.equal(value, source_state[name])
                               for name, value in model.state_dict().items())
                check, nlls = verify_cached(model)
                verify_nll(model, train)
                verify_nll(model, dev)
                codes = encode(model, dev)
                directory = seed_dir / arm
                if arm == "E0004":
                    directory.mkdir()
                    selection = {"threshold": locked_threshold, "validation_free_f1": locked_f1}
                else:
                    selection = select_threshold(model, codes, target, directory)
                    assert nlls["dev_eligible"].mean().item() == fit_results[arm]["validation_nll"]
                threshold = selection["threshold"]
                reloaded = create_model().eval().requires_grad_(False)
                saved = torch.load(fit_results[arm]["checkpoint"], weights_only=True, map_location="cpu")
                reloaded.load_state_dict(saved["model"])
                reloaded_codes = encode(reloaded, dev)
                assert torch.equal(reloaded_codes, codes)
                arm_result = {**fit_results[arm], **selection, "cached_vs_original_nll_max_abs": check,
                              "historical_sequential_nll_verified": True, "fresh_model_reload_predictions_exact": True, "conditions": {}}
                for condition, condition_codes in (("matched", codes), ("shuffled", codes[donors])):
                    residual = model.residual(condition_codes)

                    def score_targets(scoring_targets):
                        cover = rollout(model, residual, threshold)
                        return cover, metrics(cover.unsqueeze(1), scoring_targets)

                    predicted, scores = score_targets(target)
                    reloaded_input = reloaded_codes if condition == "matched" else reloaded_codes[donors]
                    reloaded_prediction = rollout(reloaded, reloaded.residual(reloaded_input), threshold)
                    assert torch.equal(predicted, reloaded_prediction)
                    regenerated, rescored = score_targets(altered)
                    assert torch.equal(predicted, regenerated)
                    assert not torch.equal(scores["f1"], rescored["f1"])
                    valid = baseline.valid_cover(predicted)
                    assert valid.all()
                    nll = model.nll(residual, *dev[-2:])
                    if condition == "matched":
                        torch.testing.assert_close(nll, nlls["dev_eligible"])
                        assert abs(pack(scores)["f1"] - selection["validation_free_f1"]) <= (
                            1e-6 if arm == "E0004" else 0)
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
    primary = summary["paired"]["candidate_minus_E0004"]
    summary["qualifies"] = (primary["mean_delta"] >= 0.005 and min(primary["seed_deltas"].values()) > 0
                            and primary["interval_95"][0] > 0)
    summary["evaluation_and_fitting_seconds"] = time.perf_counter() - started
    baseline.write(output / "summary.json", summary)


if __name__ == "__main__":
    main()
