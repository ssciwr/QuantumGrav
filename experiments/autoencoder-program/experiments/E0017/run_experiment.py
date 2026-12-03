"""E0017 paired second-pass neighbor residual experiment."""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import platform
import sys
import time
import types
from pathlib import Path
from statistics import median
import torch.nn.functional as F

import torch
import yaml

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parents[3]
E0004 = HERE.parent / "E0004/run_experiment.py"
E0016_RUNNER = HERE.parent / "E0016/run_experiment.py"
E0016_ARCHIVE_SHA = "090c9627d9517e38eb125f7a18d7dd9180f5e7ba1392bfaa84cb3d1c471b4abb"
E0006_RUNNER_SHA = "552eaf10a124d2bd1098f058ab3958de70515f1b13ff01013acd02c8a633ba26"
PLAN_SHA = "a9892155cc55518c7f4df88393ca2fd8679c5837891c75181e498b35ae94d7c9"
LAUNCH_HEAD = "663bf22c426bc1b53da3bf2cd92f6f75ef23ad26"
CHECKPOINTS = {
    7: "378e2a405116aacc30c94229101ac2a2b4c7432a21e3f48e041922143576f07c",
    17: "45c77ddad1fbcc2beea283b9e9eef05d8ec77ffb33cb445351aa41f5aa731198",
}
REPLAY = {7: (0.56, 0.8415342168882489), 17: (0.52, 0.8383849076926708)}
E0004_SHA = "92412970b036e952477536427799ee6d360390f210662ab51da75ba55976215e"
E0004_ARCHIVE_SHA = "498944ed176386588d01c7936422f4c92860f898fc50c86edcfd29cee40693f2"
COEFFICIENT = 0.25


def load_e0004():
    assert hashlib.sha256(E0004.read_bytes()).hexdigest() == E0004_SHA
    spec = importlib.util.spec_from_file_location("e0004_runner", E0004)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def install_neighbor_residual(model):
    """Install the unchanged E0009 first residual pass."""
    model.second.register_parameter(
        "neighbor_residual", torch.nn.Parameter(torch.zeros((16, 32), dtype=torch.float32)))
    original = model.encode

    def encode_with_neighbor_residual(self, features, incoming, outgoing):
        z = original(features, incoming, outgoing)
        messages = torch.cat((incoming @ z, outgoing @ z), dim=-1)
        return z + F.linear(messages, self.second.neighbor_residual)

    model.encode = types.MethodType(encode_with_neighbor_residual, model)
    return model


def install_second_neighbor_residual(model):
    """Append E0017's zero-initialized residual pass to the complete E0016 encoder."""
    model.second.register_parameter(
        "neighbor_residual_second", torch.nn.Parameter(torch.zeros((16, 32), dtype=torch.float32)))
    original = model.encode

    def encode_with_second_neighbor_residual(self, features, incoming, outgoing):
        z = original(features, incoming, outgoing)
        messages = torch.cat((incoming @ z, outgoing @ z), dim=-1)
        return z + F.linear(messages, self.second.neighbor_residual_second)

    model.encode = types.MethodType(encode_with_second_neighbor_residual, model)
    return model


def verify_second_pass_orientation():
    class Toy(torch.nn.Module):
        def __init__(self, z):
            super().__init__()
            self.second = torch.nn.Module()
            self.z = z

        def encode(self, features, incoming, outgoing):
            return self.z

    z = torch.arange(48, dtype=torch.float32).reshape(3, 16) / 17
    incoming = torch.tensor([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]])
    outgoing = torch.tensor([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
    toy = install_second_neighbor_residual(Toy(z))
    weight = torch.arange(512, dtype=torch.float32).reshape(16, 32) / 101
    with torch.no_grad():
        toy.second.neighbor_residual_second.copy_(weight)
    messages = torch.cat((incoming @ z, outgoing @ z), dim=-1)
    observed = toy.encode(None, incoming, outgoing)
    expected = z + F.linear(messages, weight)
    reversed_expected = z + F.linear(torch.cat((outgoing @ z, incoming @ z), dim=-1), weight)
    torch.testing.assert_close(observed, expected, rtol=0, atol=0)
    assert not torch.equal(observed, reversed_expected)
    return {"fixture_shape": [3, 16], "weight_shape": [16, 32],
            "incoming_outgoing_nonsymmetric": True, "explicit_formula_exact": True,
            "reversed_concatenation_distinguished": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-checkout", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resume-fits", action="store_true",
                        help="reuse completed registered fits and continue missing fits/scoring")
    parser.add_argument("--archive-root", type=Path,
                        help="archive root when output is a nested preflight directory")
    parser.add_argument("--preflight-only", action="store_true",
                        help="run all starting-state and callback checks without optimizer updates")
    args = parser.parse_args()
    assert hashlib.sha256(E0016_RUNNER.read_bytes()).hexdigest() == "34eed62db63301f0273df0990efc6f8fad64732a8ab921ff42ddfe9894569308"
    e0004 = load_e0004()
    e0003 = e0004.load_e0003()
    digest, read, encode = e0003.digest, e0003.read, e0003.encode
    output = args.output.resolve(strict=True)
    archive_root = args.archive_root.resolve(strict=True) if args.archive_root else output.parents[1]
    e0016_root = archive_root / "E0016/attempt-01"
    e0016_manifest_path = e0016_root / "artifact-manifest.json"
    assert digest(e0016_manifest_path) == E0016_ARCHIVE_SHA
    e0016_archive = read(e0016_manifest_path)
    e0016_files = {item["path"]: item for item in e0016_archive["artifacts"]}

    def verify_e0016(path):
        item = e0016_files[str(path.relative_to(e0016_root))]
        assert path.stat().st_size == item["size_bytes"]
        assert digest(path) == item["sha256"]
        return item["sha256"]

    b0000 = archive_root / "B0000/attempt-01"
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
    e0016_provenance = read(e0016_root / "provenance.json")

    historical = args.main_checkout / "analysis/atom_tables/autoencoder"
    sys.path.insert(0, str(historical))
    from evaluate_decoding import metrics, pack, rollout
    from test_parent_scorer import NonlinearScorer, cache_likelihood, collate, link_nll, select_threshold
    from train import AtomAutoencoder, get_loader, initialize, prepare, verify_nll
    import QuantumGrav.models.autoregressive_decoder as decoder

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    orientation_check = verify_second_pass_orientation()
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
    assert int(omitted.sum()) == e0016_provenance["train_omitted_negatives"]
    e0016_cohort = e0016_root / "cohort.json"
    assert verify_e0016(e0016_cohort) == cohort_sha
    assert e0016_archive["experiment_id"] == "E0016"
    baseline.write(output / "cohort.json", cohort)
    settings = {
        "epochs": e0002.EPOCHS, "batch_size": BATCH, "learning_rate": e0002.LEARNING_RATE,
        "gradient_clip_norm": e0002.CLIP, "optimizer": "fresh Adam",
        "trainable_in_control": ["first", "second", "query", "key", "mlp"],
        "trainable_in_candidate": ["first", "second", "second.neighbor_residual", "second.neighbor_residual_second", "query", "key", "mlp"],
        "omitted_negative_coefficient": COEFFICIENT,
        "candidate_architecture": {
            "factory": "E0004 birth_gap_scorer(NonlinearScorer) plus E0009 first residual, then zero-init E0017 second residual",
            "source": "AtomAutoencoder(base, latent, 48, birth_only=False)",
            "base_and_latent": "initialize(parsed_decoder_yaml, seed, 64)",
            "parameter": "second.neighbor_residual_second", "shape": [16, 32], "initialization": "all zeros",
            "formula": "z + linear(concat(incoming @ z, outgoing @ z), W2) after E0016 encoder output",
            "bias": False, "activation": False,
        },
        "checkpoint_rule": "earliest minimum full development mean summed link NLL, including epoch 0",
        "threshold_rule": "lowest maximizer of development mean free F1 on grid",
        "threshold_grid": [n / 100 for n in range(1, 100)],
        "device": "cpu", "threads": 1, "interop_threads": 1, "deterministic": True,
        "code_shape_per_graph": [64, 16], "code_dtype": "float32",
    }
    provenance = {
        "experiment": "E0017", "base_commit": "f49870b0ef649d1c743652c9e591d81f483fe5bd",
        "launch_head": LAUNCH_HEAD, "plan_sha256": PLAN_SHA,
        "E0016_runner_sha256": "34eed62db63301f0273df0990efc6f8fad64732a8ab921ff42ddfe9894569308",
        "E0016_archive_manifest_sha256": E0016_ARCHIVE_SHA,
        "E0016_archive_manifest": str(e0016_manifest_path),
        "E0002_runner_sha256": e0003.E0002_SHA,
        "E0003_runner_sha256": e0004.E0003_SHA,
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
    previous_settings = e0016_provenance["settings"]
    for field in ("epochs", "batch_size", "learning_rate", "gradient_clip_norm", "optimizer",
                  "threshold_grid", "device", "threads", "interop_threads", "deterministic",
                  "code_shape_per_graph", "code_dtype"):
        assert settings[field] == previous_settings[field], field
    assert COEFFICIENT == previous_settings["omitted_negative_coefficient"]
    assert provenance["audit_source_sha256"] == e0016_provenance["audit_source_sha256"]
    provenance_path = output / "provenance.json"
    if args.resume_fits and provenance_path.exists():
        prior_provenance = read(provenance_path)
        provenance["experiment_source_sha256"] = prior_provenance["experiment_source_sha256"]
        provenance["resume_history"] = prior_provenance.get("resume_history", []) + [{
            "mode": "reuse completed fits; continue missing fits and score",
            "runner_sha256": digest(HERE / "run_experiment.py"),
        }]
    baseline.write(provenance_path, provenance)
    dev = prepared["validation"]
    target = dev[-2]
    recipients = torch.arange(len(target))
    donors = recipients.roll(1)
    assert (donors != recipients).all() and len(donors.unique()) == len(recipients)
    altered = target[donors]
    assert not torch.equal(target, altered)
    contrasts = {
        "candidate_minus_E0016": (("candidate", "matched"), ("E0016", "matched")),
        "candidate_minus_control": (("candidate", "matched"), ("control", "matched")),
        "control_minus_E0016": (("control", "matched"), ("E0016", "matched")),
        "candidate_matched_minus_shuffled": (("candidate", "matched"), ("candidate", "shuffled")),
        "control_matched_minus_shuffled": (("control", "matched"), ("control", "shuffled")),
    }
    differences = {name: [] for name in contrasts}
    summary = {"seeds": {}}
    started = time.perf_counter()
    candidate_type = e0004.birth_gap_scorer(NonlinearScorer)
    for seed, checkpoint_sha in CHECKPOINTS.items():
        seed_dir = output / str(seed)
        seed_dir.mkdir(exist_ok=args.resume_fits)
        original = archive_results / str(seed)
        config = original / "decoder.yaml"
        relative = f"{seed}/candidate/checkpoint.pt"
        source_path = e0016_root / relative
        assert verify_e0016(source_path) == checkpoint_sha
        config_sha = verify_archive_input(config)
        reference = e0016_provenance["inputs"][str(seed)]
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

        def create_model(neighbor_second=False):
            model = candidate_type(AtomAutoencoder(base, latent, 48, birth_only=False))
            model = install_neighbor_residual(model)
            return install_second_neighbor_residual(model) if neighbor_second else model

        e0016_model = create_model()
        checkpoint = torch.load(source_path, weights_only=True, map_location="cpu")
        e0016_state = checkpoint["model"]
        e0016_model.load_state_dict(e0016_state, strict=True)
        e0016_model.eval().requires_grad_(False)
        frozen_state = torch.load(frozen_reference, weights_only=True, map_location="cpu")["model"]
        for name, value in e0016_state.items():
            if not name.startswith(e0002.HEAD + e0002.ENCODER):
                assert torch.equal(value, frozen_state[name]), name
        control = create_model()
        control.load_state_dict(e0016_state, strict=True)
        control_source_state = {name: value.detach().clone() for name, value in control.state_dict().items()}
        assert set(control_source_state) == set(e0016_state)
        assert all(torch.equal(value, control_source_state[name]) for name, value in e0016_state.items())
        candidate = create_model(neighbor_second=True)
        missing, unexpected = candidate.load_state_dict(e0016_state, strict=False)
        assert missing == ["second.neighbor_residual_second"] and not unexpected
        assert torch.equal(candidate.second.neighbor_residual_second, torch.zeros((16, 32)))
        candidate_source_state = {name: value.detach().clone()
                                  for name, value in candidate.state_dict().items()}
        assert set(candidate_source_state) == set(e0016_state) | {"second.neighbor_residual_second"}
        assert all(torch.equal(value, candidate_source_state[name]) for name, value in e0016_state.items())
        assert candidate.mlp.birth_gap_weight.shape == (32,)
        control.eval()
        candidate.eval()
        models = {"E0016": e0016_model, "control": control, "candidate": candidate}
        source_epoch = checkpoint["epoch"]
        locked_threshold, locked_f1 = REPLAY[seed]
        initial_codes = {fold: encode(e0016_model, data) for fold, data in prepared.items()}
        cache = {fold: cache_likelihood(e0016_model, data, initial_codes[fold], BATCH)
                 for fold, data in prepared.items()}
        all_pair_cache = cache_likelihood(
            e0016_model, (*train[:-1], ordered), initial_codes["train"], BATCH)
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
            initial_residual = e0016_model.residual(initial_codes["validation"])
            prediction = rollout(e0016_model, initial_residual, locked_threshold)
            assert abs(pack(metrics(prediction.unsqueeze(1), target))["f1"] - locked_f1) <= 1e-6
            for arm in ("control", "candidate"):
                assert torch.equal(encode(models[arm], dev), initial_codes["validation"])
                assert torch.equal(models[arm].residual(encode(models[arm], dev)), initial_residual)
                assert torch.equal(rollout(models[arm], models[arm].residual(encode(models[arm], dev)),
                                           locked_threshold), prediction)
            initial_checks, initial_nll = verify_cached(e0016_model)
            assert initial_nll["dev_eligible"].mean().item() == checkpoint["validation_nll"]
            for indices in torch.arange(len(train[0])).split(BATCH):
                original_codes = initial_codes["train"][indices]
                expected = (initial_nll["train_eligible"][indices]
                            + COEFFICIENT * initial_nll["train_omitted_negatives"][indices])
                for arm in ("control", "candidate"):
                    model = models[arm]
                    codes = model.encode(*(part[indices] for part in train[:3]))
                    assert codes.requires_grad is False
                    assert torch.equal(codes, original_codes)
                    assert torch.equal(model.residual(codes), e0016_model.residual(original_codes))
                    torch.testing.assert_close(train_batch(model, indices, True), expected, rtol=0, atol=0)
            assert torch.equal(validation_loss(control, True), initial_nll["dev_eligible"])
            assert torch.equal(validation_loss(candidate, True), initial_nll["dev_eligible"])
            preflight = {}
            preflight["synthetic_orientation"] = orientation_check
            for arm in ("control", "candidate"):
                model = models[arm]
                current = encode(model, dev)
                callback = validation_loss(model, True)
                original_nll = model.nll(model.residual(current), dev[-2], dev[-1])
                torch.testing.assert_close(callback, original_nll, rtol=1.3e-6, atol=1e-5)
                preflight[arm] = {"initial_max_abs": (callback-original_nll).abs().max().item()}
            snapshots = {"control": control.first.weight.detach().clone(),
                         "candidate": candidate.second.neighbor_residual_second.detach().clone()}
            stale = initial_codes["validation"].clone()
            control.first.weight[0, 0].add_(0.01)
            candidate.second.neighbor_residual_second[0, 0] = 0.001
            for arm, model in (("control", control), ("candidate", candidate)):
                current = encode(model, dev)
                callback = validation_loss(model, True)
                original_nll = model.nll(model.residual(current), dev[-2], dev[-1])
                stale_nll = link_nll(model, (stale, *validation_batch[1:]))
                torch.testing.assert_close(callback, original_nll, rtol=1.3e-6, atol=1e-5)
                assert not torch.equal(current, stale)
                assert (callback-stale_nll).abs().max().item() > 0
                preflight[arm].update({"perturbed_codes_differ_from_stale": True,
                                       "callback_max_abs_vs_original": (callback-original_nll).abs().max().item(),
                                       "callback_max_abs_vs_stale": (callback-stale_nll).abs().max().item()})
            control.first.weight.copy_(snapshots["control"])
            candidate.second.neighbor_residual_second.copy_(snapshots["candidate"])
            assert torch.equal(control.first.weight, snapshots["control"])
            assert torch.equal(candidate.second.neighbor_residual_second, snapshots["candidate"])
            assert torch.equal(encode(control, dev), initial_codes["validation"])
            assert torch.equal(encode(candidate, dev), initial_codes["validation"])
            preflight_path = seed_dir / ("validation-preflight-resume.json" if args.resume_fits
                                         else "validation-preflight.json")
            baseline.write(preflight_path, preflight)
            torch.save({"model": e0016_state, "epoch": source_epoch,
                        "validation_nll": checkpoint["validation_nll"]}, seed_dir / "source_snapshot.pt")
        if args.preflight_only:
            print(f"Seed {seed} full starting-state and callback preflight passed", flush=True)
            continue
        fit_results = {"E0016": {"epoch": source_epoch, "fit_seconds": 0.0, "optimizer_steps": 0,
                                 "validation_nll": checkpoint["validation_nll"],
                                 "checkpoint": str(source_path), "checkpoint_sha256": checkpoint_sha}}
        fit_traces = {}
        for arm, model, start_state in (("control", control, control_source_state),
                                        ("candidate", candidate, candidate_source_state)):
            directory = seed_dir / arm
            if args.resume_fits and (directory / "checkpoint.pt").exists():
                saved = torch.load(directory / "checkpoint.pt", weights_only=True, map_location="cpu")
                model.load_state_dict(saved["model"], strict=True)
                trace_record = read(directory / "actual_update_trace.json")
                trace = trace_record["batches"]
                assert len(trace) == trace_record["optimizer_steps"] == 720
                fit_results[arm] = {
                    **{key: saved[key] for key in ("epoch", "validation_nll")},
                    "fit_seconds": None, "optimizer_steps": len(trace),
                    "encoder_gradient_max": trace_record["parameter_gradient_max"],
                    "encoder_final_change_max": trace_record["parameter_final_change_max"],
                    "encoder_selected_change_max": trace_record["parameter_selected_change_max"],
                    "checkpoint": str(directory / "checkpoint.pt"),
                    "checkpoint_sha256": digest(directory / "checkpoint.pt"),
                    "fit_trace_reused": True,
                }
                if arm == "candidate":
                    assert trace_record["neighbor_residual_audit"]["updates_with_gradients"] == 720
                    assert trace_record["neighbor_residual_audit"]["gradient_max"] > 0
                fit_traces[arm] = trace
                print(f"Seed {seed} reusing completed {arm} fit artifacts", flush=True)
                continue
            directory.mkdir(exist_ok=args.resume_fits)
            print(f"Seed {seed} fitting {arm} with omitted-negative weight {COEFFICIENT}", flush=True)
            w_audit = None
            original_adam_step = torch.optim.Adam.step
            if arm == "candidate":
                w_start = model.second.neighbor_residual_second.detach().clone()
                w_audit = {"gradient_max": 0.0, "max_step_change": 0.0, "updates": 0}

                def audited_adam_step(optimizer, *args, **kwargs):
                    parameter = model.second.neighbor_residual_second
                    if parameter.grad is not None:
                        w_audit["gradient_max"] = max(
                            w_audit["gradient_max"], parameter.grad.detach().abs().max().item())
                    before = parameter.detach().clone()
                    result = original_adam_step(optimizer, *args, **kwargs)
                    w_audit["max_step_change"] = max(
                        w_audit["max_step_change"], (parameter.detach() - before).abs().max().item())
                    w_audit["updates"] += 1
                    w_audit["last_after_step"] = parameter.detach().clone()
                    return result

                torch.optim.Adam.step = audited_adam_step
            try:
                fit_results[arm], trace = e0002.fit(
                    model, "joint", seed, train_batch, validation_loss, directory, start_state)
            finally:
                torch.optim.Adam.step = original_adam_step
            assert fit_results[arm]["optimizer_steps"] == 720
            fit_traces[arm] = trace
            trace_record = {
                "optimizer_steps": len(trace), "batches": trace,
                "parameter_gradient_max": fit_results[arm]["encoder_gradient_max"],
                "parameter_final_change_max": fit_results[arm]["encoder_final_change_max"],
                "parameter_selected_change_max": fit_results[arm]["encoder_selected_change_max"],
            }
            if arm == "candidate":
                w_final = w_audit["last_after_step"]
                w_selected = model.second.neighbor_residual_second.detach().clone()
                trace_record["neighbor_residual_audit"] = {
                    "parameter": "second.neighbor_residual_second", "shape": [16, 32],
                    "gradient_max": w_audit["gradient_max"], "updates_with_gradients": w_audit["updates"],
                    "max_single_update_change": w_audit["max_step_change"],
                    "final_fit_change_max": (w_final - w_start).abs().max().item(),
                    "selected_checkpoint_change_max": (w_selected - w_start).abs().max().item(),
                    "final_fit_differs_from_epoch0": not torch.equal(w_final, w_start),
                    "selected_differs_from_epoch0": not torch.equal(w_selected, w_start),
                }
                assert w_audit["updates"] == 720 and w_audit["gradient_max"] > 0
                assert not torch.equal(w_final, w_start)
            baseline.write(directory / "actual_update_trace.json", trace_record)
        update_reference = e0016_root / str(seed) / "executed_update_order.json"
        expected_trace = e0016_files[str(update_reference.relative_to(e0016_root))]
        assert update_reference.stat().st_size == expected_trace["size_bytes"]
        assert verify_e0016(update_reference) == expected_trace["sha256"]
        assert fit_traces["control"] == fit_traces["candidate"] == read(update_reference)["candidate"]
        baseline.write(seed_dir / "executed_update_order.json", {"control": fit_traces["control"],
                                                                  "candidate": fit_traces["candidate"]})
        seed_summary = {"arms": {}, "checks": {
            "initial_state_loss_residual_and_prediction_exact": True,
            "update_order_matches_E0016": True,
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
                if arm == "E0016":
                    assert all(torch.equal(value, e0016_state[name])
                               for name, value in model.state_dict().items())
                else:
                    selected_state = torch.load(fit_results[arm]["checkpoint"],
                                                 weights_only=True, map_location="cpu")["model"]
                    assert all(torch.equal(value, selected_state[name])
                               for name, value in model.state_dict().items())
                    callback_nll = validation_loss(model, True)
                    selected_info = torch.load(fit_results[arm]["checkpoint"],
                                               weights_only=True, map_location="cpu")
                    comparison_codes = encode(model, dev)
                    original_callback_reference = model.nll(
                        model.residual(comparison_codes), dev[-2], dev[-1])
                    torch.testing.assert_close(callback_nll, original_callback_reference,
                                               rtol=1.3e-6, atol=1e-5)
                    mean_error = abs(callback_nll.mean().item() - selected_info["validation_nll"])
                    torch.testing.assert_close(callback_nll.mean(),
                        torch.as_tensor(selected_info["validation_nll"], dtype=callback_nll.dtype),
                        rtol=1.3e-6, atol=1e-5)
                    baseline.write(seed_dir / f"{arm}-selected-validation-callback.json", {
                        "callback_shape": list(callback_nll.shape),
                        "original_reference_shape": list(original_callback_reference.shape),
                        "vector_max_abs_error": (callback_nll-original_callback_reference).abs().max().item(),
                        "vector_rtol": 1.3e-6, "vector_atol": 1e-5,
                        "checkpoint_mean_nll": selected_info["validation_nll"],
                        "callback_mean_nll": callback_nll.mean().item(), "mean_abs_error": mean_error,
                        "mean_rtol": 1.3e-6, "mean_atol": 1e-5,
                    })
                check, nlls = verify_cached(model)
                verify_nll(model, train)
                verify_nll(model, dev)
                codes = encode(model, dev)
                directory = seed_dir / arm
                if arm == "E0016":
                    directory.mkdir(exist_ok=args.resume_fits)
                    selection = {"threshold": locked_threshold, "validation_free_f1": locked_f1}
                else:
                    selection = select_threshold(model, codes, target, directory)
                    assert nlls["dev_eligible"].mean().item() == fit_results[arm]["validation_nll"]
                threshold = selection["threshold"]
                reloaded = create_model(neighbor_second=(arm == "candidate")).eval().requires_grad_(False)
                if arm == "E0016":
                    reloaded.load_state_dict(e0016_state, strict=True)
                else:
                    saved = torch.load(fit_results[arm]["checkpoint"], weights_only=True, map_location="cpu")
                    reloaded.load_state_dict(saved["model"], strict=True)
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
                        assert abs(pack(scores)["f1"] - selection["validation_free_f1"]) <= 1e-6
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
    if args.preflight_only:
        return
    summary["paired"] = {name: baseline.bootstrap(deltas) for name, deltas in differences.items()}
    primary = summary["paired"]["candidate_minus_E0016"]
    summary["qualifies"] = (primary["mean_delta"] >= 0.005 and min(primary["seed_deltas"].values()) > 0
                            and primary["interval_95"][0] > 0)
    summary["evaluation_and_fitting_seconds"] = time.perf_counter() - started
    baseline.write(output / "summary.json", summary)


if __name__ == "__main__":
    main()
