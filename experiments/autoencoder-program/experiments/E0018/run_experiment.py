"""E0018 paired transitive-order supervision experiment."""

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
E0017_RUNNER = HERE.parent / "E0017/run_experiment.py"
E0017_RUNNER_SHA = "53291d55ce7d9d75bb9301f464ad66dae4ecaf71f2c7cec1c6ec2a94cd6faeb4"
E0006_RUNNER_SHA = "552eaf10a124d2bd1098f058ab3958de70515f1b13ff01013acd02c8a633ba26"
E0017_ARCHIVE_SHA = "f1d59a394d71702bba4330f9240896cfaf72192d442e961d53c9dcb01becee31"
PLAN_SHA = "332ec8bdd9d8ff3bf84fa0abdbcad747ab82ba4fd344eb2af8203a48c823f652"
LAUNCH_HEAD = "f922fd7a4c98ff93b37942ec9c29ca4077a20629"
CHECKPOINTS = {
    7: "a6dd5e779070919d173c5b0e4a9f0650727c64dea60e64ed9201bc2e68473102",
    17: "423fecfdab8440d4a6df371aba483277f49ffff7122811b59ea92de99746904e",
}
REPLAY = {7: (0.59, 0.8469707779586315), 17: (0.56, 0.8432101774960756)}
E0004_SHA = "92412970b036e952477536427799ee6d360390f210662ab51da75ba55976215e"
E0004_ARCHIVE_SHA = "498944ed176386588d01c7936422f4c92860f898fc50c86edcfd29cee40693f2"
COEFFICIENT = 0.25
AUX_COEFFICIENT = 0.02
REACH_WIDTH = 8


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


def install_reachability_head(model, seed):
    """Install training-only seeded bilinear reachability projections."""
    generator = torch.Generator(device="cpu").manual_seed(6000 + seed)
    key = torch.randn((REACH_WIDTH, 16), generator=generator, dtype=torch.float32) * 0.01
    query = torch.randn((REACH_WIDTH, 16), generator=generator, dtype=torch.float32) * 0.01
    model.second.register_parameter("reach_key", torch.nn.Parameter(key.clone()))
    model.second.register_parameter("reach_query", torch.nn.Parameter(query.clone()))
    return model


def transitive_closure(cover):
    """Return Boolean closure for one directed cover matrix."""
    assert cover.dtype == torch.bool and cover.ndim == 2 and cover.shape[0] == cover.shape[1]
    n = cover.shape[0]
    closure = cover.clone()
    for middle in range(n):
        closure |= closure[:, middle, None] & closure[middle, None, :]
    return closure


def verify_transitive_closure_and_head():
    # 0 -> 1 -> 2, with atom 3 incomparable to the chain.
    cover = torch.zeros((4, 4), dtype=torch.bool)
    cover[0, 1] = cover[1, 2] = True
    closure = transitive_closure(cover)
    assert closure[0, 2] and closure[0, 1] and closure[1, 2]
    assert not closure[2, 0] and not closure[1, 0] and not closure[0, 3]
    assert not closure.tril().any()
    return {"fixture": "0->1->2 plus incomparable 3", "two_hop_positive": bool(closure[0, 2]),
            "reverse_ordered_exclusion": not bool(closure[2, 0]),
            "nonedge_negative": not bool(closure[0, 3]), "cover_edges_preserved": bool((cover <= closure).all())}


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
    assert hashlib.sha256(E0017_RUNNER.read_bytes()).hexdigest() == E0017_RUNNER_SHA
    e0004 = load_e0004()
    e0003 = e0004.load_e0003()
    digest, read, encode = e0003.digest, e0003.read, e0003.encode
    output = args.output.resolve(strict=True)
    archive_root = args.archive_root.resolve(strict=True) if args.archive_root else output.parents[1]
    e0017_root = archive_root / "E0017/attempt-01"
    e0017_manifest_path = e0017_root / "artifact-manifest.json"
    assert digest(e0017_manifest_path) == E0017_ARCHIVE_SHA
    e0017_archive = read(e0017_manifest_path)
    assert e0017_archive["experiment_id"] == "E0017"
    e0017_files = {item["path"]: item for item in e0017_archive["artifacts"]}

    def verify_e0017(path):
        item = e0017_files[str(path.relative_to(e0017_root))]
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
    e0017_provenance = read(e0017_root / "provenance.json")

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
    closure_check = verify_transitive_closure_and_head()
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
    assert int(omitted.sum()) == e0017_provenance["train_omitted_negatives"]
    assert verify_e0017(e0017_root / "cohort.json") == cohort_sha
    baseline.write(output / "cohort.json", cohort)
    settings = {
        "epochs": e0002.EPOCHS, "batch_size": BATCH, "learning_rate": e0002.LEARNING_RATE,
        "gradient_clip_norm": e0002.CLIP, "optimizer": "fresh Adam",
        "trainable_in_control": ["first", "second", "second.neighbor_residual", "second.neighbor_residual_second", "query", "key", "mlp"],
        "trainable_in_candidate": ["first", "second", "second.neighbor_residual", "second.neighbor_residual_second", "second.reach_key", "second.reach_query", "query", "key", "mlp"],
        "omitted_negative_coefficient": COEFFICIENT,
        "reachability_bce_coefficient": AUX_COEFFICIENT,
        "reachability_labels": "Boolean transitive closure of original train covers, all ordered i<j pairs",
        "candidate_architecture": {
            "factory": "E0004 birth_gap_scorer(NonlinearScorer) plus E0009 and E0017 two-residual encoder, with training-only reachability head",
            "source": "AtomAutoencoder(base, latent, 48, birth_only=False)",
            "base_and_latent": "initialize(parsed_decoder_yaml, seed, 64)",
            "parameters": {"second.reach_key": [8, 16], "second.reach_query": [8, 16]},
            "initialization": "two consecutive torch.randn draws on local CPU Generator seed 6000 + model seed, key then query, scaled by 0.01",
            "formula": "(linear(codes, reach_key) @ linear(codes, reach_query).T) / sqrt(8)",
            "bias": False, "inference_path": False,
        },
        "checkpoint_rule": "earliest minimum full development mean summed link NLL, including epoch 0",
        "threshold_rule": "lowest maximizer of development mean free F1 on grid",
        "threshold_grid": [n / 100 for n in range(1, 100)],
        "device": "cpu", "threads": 1, "interop_threads": 1, "deterministic": True,
        "code_shape_per_graph": [64, 16], "code_dtype": "float32",
    }
    provenance = {
        "experiment": "E0018", "base_commit": "fb8a6169256371630832ef38b83032ab16564006",
        "launch_head": LAUNCH_HEAD, "plan_sha256": PLAN_SHA,
        "E0017_runner_sha256": E0017_RUNNER_SHA,
        "E0017_archive_manifest_sha256": E0017_ARCHIVE_SHA,
        "E0017_archive_manifest": str(e0017_manifest_path),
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
    previous_settings = e0017_provenance["settings"]
    for field in ("epochs", "batch_size", "learning_rate", "gradient_clip_norm", "optimizer",
                  "threshold_grid", "device", "threads", "interop_threads", "deterministic",
                  "code_shape_per_graph", "code_dtype"):
        assert settings[field] == previous_settings[field], field
    assert COEFFICIENT == previous_settings["omitted_negative_coefficient"]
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
        "candidate_minus_E0017": (("candidate", "matched"), ("E0017", "matched")),
        "candidate_minus_control": (("candidate", "matched"), ("control", "matched")),
        "control_minus_E0017": (("control", "matched"), ("E0017", "matched")),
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
        source_path = e0017_root / relative
        assert verify_e0017(source_path) == checkpoint_sha
        config_sha = verify_archive_input(config)
        reference = e0017_provenance["inputs"][str(seed)]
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

        def create_model(reachability=False):
            model = candidate_type(AtomAutoencoder(base, latent, 48, birth_only=False))
            model = install_neighbor_residual(model)
            model = install_second_neighbor_residual(model)
            return install_reachability_head(model, seed) if reachability else model

        e0017_model = create_model()
        checkpoint = torch.load(source_path, weights_only=True, map_location="cpu")
        e0017_state = checkpoint["model"]
        e0017_model.load_state_dict(e0017_state, strict=True)
        e0017_model.eval().requires_grad_(False)
        frozen_state = torch.load(frozen_reference, weights_only=True, map_location="cpu")["model"]
        for name, value in e0017_state.items():
            if not name.startswith(e0002.HEAD + e0002.ENCODER):
                assert torch.equal(value, frozen_state[name]), name
        control = create_model()
        control.load_state_dict(e0017_state, strict=True)
        control_source_state = {name: value.detach().clone() for name, value in control.state_dict().items()}
        assert set(control_source_state) == set(e0017_state)
        assert all(torch.equal(value, control_source_state[name]) for name, value in e0017_state.items())
        candidate = create_model(reachability=True)
        missing, unexpected = candidate.load_state_dict(e0017_state, strict=False)
        assert missing == ["second.reach_key", "second.reach_query"] and not unexpected
        candidate_source_state = {name: value.detach().clone()
                                  for name, value in candidate.state_dict().items()}
        assert set(candidate_source_state) == set(e0017_state) | {"second.reach_key", "second.reach_query"}
        assert all(torch.equal(value, candidate_source_state[name]) for name, value in e0017_state.items())
        assert candidate.second.reach_key.shape == candidate.second.reach_query.shape == (REACH_WIDTH, 16)
        init_generator = torch.Generator(device="cpu").manual_seed(6000 + seed)
        expected_key = torch.randn((REACH_WIDTH, 16), generator=init_generator) * 0.01
        expected_query = torch.randn((REACH_WIDTH, 16), generator=init_generator) * 0.01
        torch.testing.assert_close(candidate.second.reach_key, expected_key, rtol=0, atol=0)
        torch.testing.assert_close(candidate.second.reach_query, expected_query, rtol=0, atol=0)
        assert candidate.mlp.birth_gap_weight.shape == (32,)
        control.eval()
        candidate.eval()
        models = {"E0017": e0017_model, "control": control, "candidate": candidate}
        source_epoch = checkpoint["epoch"]
        locked_threshold, locked_f1 = REPLAY[seed]
        initial_codes = {fold: encode(e0017_model, data) for fold, data in prepared.items()}
        cache = {fold: cache_likelihood(e0017_model, data, initial_codes[fold], BATCH)
                 for fold, data in prepared.items()}
        all_pair_cache = cache_likelihood(
            e0017_model, (*train[:-1], ordered), initial_codes["train"], BATCH)
        omitted_cache = []
        for graph, (codes, parents, children, logits, targets) in enumerate(all_pair_cache):
            keep = omitted[graph, parents, children]
            assert keep.sum() == omitted[graph].sum()
            assert not targets[keep].any()
            omitted_cache.append((codes, parents[keep], children[keep], logits[keep], targets[keep]))
        train_ids = [row["sample_id"] for row in cohort["train"]]
        assert len(train_ids) == len(set(train_ids)) == len(train[-2])
        closure_by_id = {sample_id: transitive_closure(train[-2][index])
                         for index, sample_id in enumerate(train_ids)}
        closure = torch.stack([closure_by_id[sample_id] for sample_id in train_ids])
        pair_indices = torch.triu_indices(64, 64, offset=1)
        closure_targets = closure[:, pair_indices[0], pair_indices[1]].to(torch.float32)
        assert closure.shape == (384, 64, 64) and closure_targets.shape == (384, 2016)
        assert (train[-2] <= closure).all() and not closure.tril().any()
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
                "reachability_closure_shape": list(closure.shape), "reachability_pairs_per_graph": 2016,
                "reachability_positive_labels": int(closure_targets.sum()),
                "reachability_graph_id_order_sha256": hashlib.sha256(
                    "\n".join(train_ids).encode()).hexdigest(),
                "reachability_labels_keyed_by": "sample_id in B0000-restricted original train cohort order",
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
            loss = loss + COEFFICIENT * link_nll(model, (codes, *negatives[1:]))
            if hasattr(model.second, "reach_key"):
                key = F.linear(codes, model.second.reach_key)
                query = F.linear(codes, model.second.reach_query)
                logits = (key @ query.transpose(-1, -2)) / (REACH_WIDTH ** 0.5)
                selected = logits[:, pair_indices[0], pair_indices[1]]
                labels = closure_targets[indices]
                auxiliary = F.binary_cross_entropy_with_logits(selected, labels, reduction="none").sum(-1)
                return loss + AUX_COEFFICIENT * auxiliary
            return loss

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
            initial_residual = e0017_model.residual(initial_codes["validation"])
            prediction = rollout(e0017_model, initial_residual, locked_threshold)
            assert abs(pack(metrics(prediction.unsqueeze(1), target))["f1"] - locked_f1) <= 1e-6
            for arm in ("control", "candidate"):
                assert torch.equal(encode(models[arm], dev), initial_codes["validation"])
                assert torch.equal(models[arm].residual(encode(models[arm], dev)), initial_residual)
                assert torch.equal(rollout(models[arm], models[arm].residual(encode(models[arm], dev)),
                                           locked_threshold), prediction)
            initial_checks, initial_nll = verify_cached(e0017_model)
            assert initial_nll["dev_eligible"].mean().item() == checkpoint["validation_nll"]
            for indices in torch.arange(len(train[0])).split(BATCH):
                original_codes = initial_codes["train"][indices]
                base_expected = (initial_nll["train_eligible"][indices]
                                 + COEFFICIENT * initial_nll["train_omitted_negatives"][indices])
                for arm in ("control", "candidate"):
                    model = models[arm]
                    codes = model.encode(*(part[indices] for part in train[:3]))
                    assert codes.requires_grad is False
                    assert torch.equal(codes, original_codes)
                    assert torch.equal(model.residual(codes), e0017_model.residual(original_codes))
                    base_loss = link_nll(model, (codes, *collate(cache["train"], indices.tolist())[1:]))
                    negative = collate(omitted_cache, indices.tolist())
                    base_loss = base_loss + COEFFICIENT * link_nll(model, (codes, *negative[1:]))
                    torch.testing.assert_close(base_loss, base_expected, rtol=0, atol=0)
                    actual = train_batch(model, indices, True)
                    if arm == "control":
                        torch.testing.assert_close(actual, base_loss, rtol=0, atol=0)
                    else:
                        k = F.linear(codes, model.second.reach_key)
                        q = F.linear(codes, model.second.reach_query)
                        logits = (k @ q.transpose(-1, -2))[:, pair_indices[0], pair_indices[1]] / (REACH_WIDTH ** 0.5)
                        aux = F.binary_cross_entropy_with_logits(logits, closure_targets[indices], reduction="none").sum(-1)
                        torch.testing.assert_close(actual - base_loss, AUX_COEFFICIENT * aux, rtol=1e-6, atol=1e-5)
            # The auxiliary reaches both head tensors and the differentiable atom codes.
            with torch.enable_grad():
                sample_indices = torch.arange(4)
                sample_codes = candidate.encode(*(part[sample_indices] for part in train[:3]))
                sample_key = F.linear(sample_codes, candidate.second.reach_key)
                sample_query = F.linear(sample_codes, candidate.second.reach_query)
                sample_logits = (sample_key @ sample_query.transpose(-1, -2))[:, pair_indices[0], pair_indices[1]] / (REACH_WIDTH ** 0.5)
                sample_aux = F.binary_cross_entropy_with_logits(sample_logits, closure_targets[sample_indices], reduction="none").sum()
                gradients = torch.autograd.grad(sample_aux, (candidate.second.reach_key, candidate.second.reach_query, sample_codes))
            assert all(torch.isfinite(grad).all() and grad.abs().max().item() > 0 for grad in gradients)
            assert torch.equal(validation_loss(control, True), initial_nll["dev_eligible"])
            assert torch.equal(validation_loss(candidate, True), initial_nll["dev_eligible"])
            preflight = {}
            preflight["synthetic_orientation"] = orientation_check
            preflight["transitive_closure"] = closure_check
            preflight["reachability_gradient_max_abs"] = [grad.abs().max().item() for grad in gradients]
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
            with torch.no_grad():
                before_codes = encode(candidate, dev)
                before_validation = validation_loss(candidate, True)
                before_prediction = rollout(candidate, candidate.residual(before_codes), locked_threshold)
                before_key = candidate.second.reach_key.detach().clone()
                before_query = candidate.second.reach_query.detach().clone()
                candidate.second.reach_key.add_(0.25)
                candidate.second.reach_query.sub_(0.125)
                head_perturbed_codes = encode(candidate, dev)
                head_perturbed_validation = validation_loss(candidate, True)
                head_perturbed_prediction = rollout(candidate, candidate.residual(head_perturbed_codes), locked_threshold)
                assert torch.equal(before_codes, head_perturbed_codes)
                assert torch.equal(before_validation, head_perturbed_validation)
                assert torch.equal(before_prediction, head_perturbed_prediction)
                candidate.second.reach_key.copy_(before_key)
                candidate.second.reach_query.copy_(before_query)
                assert torch.equal(candidate.second.reach_key, before_key)
                assert torch.equal(candidate.second.reach_query, before_query)
                preflight["head_perturbation_has_no_inference_path"] = True
            preflight_path = seed_dir / ("validation-preflight-resume.json" if args.resume_fits
                                         else "validation-preflight.json")
            baseline.write(preflight_path, preflight)
            torch.save({"model": e0017_state, "epoch": source_epoch,
                        "validation_nll": checkpoint["validation_nll"]}, seed_dir / "source_snapshot.pt")
        if args.preflight_only:
            print(f"Seed {seed} full starting-state and callback preflight passed", flush=True)
            continue
        fit_results = {"E0017": {"epoch": source_epoch, "fit_seconds": 0.0, "optimizer_steps": 0,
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
                    assert trace_record["reachability_head_audit"]["updates_with_gradients"] == 720
                    assert trace_record["reachability_head_audit"]["gradient_max_by_parameter"]
                fit_traces[arm] = trace
                print(f"Seed {seed} reusing completed {arm} fit artifacts", flush=True)
                continue
            directory.mkdir(exist_ok=args.resume_fits)
            print(f"Seed {seed} fitting {arm} with omitted-negative weight {COEFFICIENT}", flush=True)
            w_audit = None
            original_adam_step = torch.optim.Adam.step
            if arm == "candidate":
                w_start = {name: getattr(model.second, name).detach().clone()
                           for name in ("reach_key", "reach_query")}
                w_audit = {"gradient_max_by_parameter": dict.fromkeys(w_start, 0.0),
                           "max_step_change_by_parameter": dict.fromkeys(w_start, 0.0), "updates": 0}

                def audited_adam_step(optimizer, *args, **kwargs):
                    before = {}
                    for name in w_start:
                        parameter = getattr(model.second, name)
                        if parameter.grad is not None:
                            w_audit["gradient_max_by_parameter"][name] = max(
                                w_audit["gradient_max_by_parameter"][name],
                                parameter.grad.detach().abs().max().item())
                        before[name] = parameter.detach().clone()
                    result = original_adam_step(optimizer, *args, **kwargs)
                    for name in w_start:
                        parameter = getattr(model.second, name)
                        w_audit["max_step_change_by_parameter"][name] = max(
                            w_audit["max_step_change_by_parameter"][name],
                            (parameter.detach() - before[name]).abs().max().item())
                    w_audit["updates"] += 1
                    w_audit["last_after_step"] = {name: getattr(model.second, name).detach().clone()
                                                   for name in w_start}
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
                w_selected = {name: getattr(model.second, name).detach().clone() for name in w_start}
                trace_record["reachability_head_audit"] = {
                    "parameters": {name: {"shape": list(w_start[name].shape),
                                           "gradient_max": w_audit["gradient_max_by_parameter"][name],
                                           "max_single_update_change": w_audit["max_step_change_by_parameter"][name],
                                           "final_fit_change_max": (w_final[name]-w_start[name]).abs().max().item(),
                                           "selected_checkpoint_change_max": (w_selected[name]-w_start[name]).abs().max().item(),
                                           "final_fit_differs_from_epoch0": not torch.equal(w_final[name], w_start[name]),
                                           "selected_differs_from_epoch0": not torch.equal(w_selected[name], w_start[name])}
                                   for name in w_start},
                    "updates_with_gradients": w_audit["updates"],
                    "gradient_max_by_parameter": w_audit["gradient_max_by_parameter"],
                }
                assert w_audit["updates"] == 720
                assert all(value > 0 for value in w_audit["gradient_max_by_parameter"].values())
                assert all(not torch.equal(w_final[name], w_start[name]) for name in w_start)
            baseline.write(directory / "actual_update_trace.json", trace_record)
        update_reference = e0017_root / str(seed) / "executed_update_order.json"
        expected_trace = e0017_files[str(update_reference.relative_to(e0017_root))]
        assert update_reference.stat().st_size == expected_trace["size_bytes"]
        assert verify_e0017(update_reference) == expected_trace["sha256"]
        assert fit_traces["control"] == fit_traces["candidate"] == read(update_reference)["candidate"]
        baseline.write(seed_dir / "executed_update_order.json", {"control": fit_traces["control"],
                                                                  "candidate": fit_traces["candidate"]})
        baseline.write(seed_dir / "fit_evidence_before_scoring.json", {
            "fit_results": fit_results,
            "trace_sha256": {arm: digest(seed_dir / arm / "actual_update_trace.json")
                             for arm in ("control", "candidate")},
            "checkpoint_sha256": {arm: digest(Path(fit_results[arm]["checkpoint"]))
                                  for arm in ("control", "candidate")},
            "both_traces_match_registered_update_order": True,
            "scoring_started_after_fit_evidence_persisted": True,
        })
        seed_summary = {"arms": {}, "checks": {
            "initial_state_loss_residual_and_prediction_exact": True,
            "update_order_matches_E0017": True,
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
                if arm == "E0017":
                    assert all(torch.equal(value, e0017_state[name])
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
                if arm == "E0017":
                    directory.mkdir(exist_ok=args.resume_fits)
                    selection = {"threshold": locked_threshold, "validation_free_f1": locked_f1}
                else:
                    selection = select_threshold(model, codes, target, directory)
                    assert nlls["dev_eligible"].mean().item() == fit_results[arm]["validation_nll"]
                threshold = selection["threshold"]
                reloaded = create_model(reachability=(arm == "candidate")).eval().requires_grad_(False)
                if arm == "E0017":
                    reloaded.load_state_dict(e0017_state, strict=True)
                elif arm == "control":
                    reloaded.load_state_dict(torch.load(fit_results[arm]["checkpoint"],
                                                        weights_only=True, map_location="cpu")["model"], strict=True)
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
    primary = summary["paired"]["candidate_minus_E0017"]
    summary["qualifies"] = (primary["mean_delta"] >= 0.005 and min(primary["seed_deltas"].values()) > 0
                            and primary["interval_95"][0] > 0)
    summary["evaluation_and_fitting_seconds"] = time.perf_counter() - started
    baseline.write(output / "summary.json", summary)


if __name__ == "__main__":
    main()
