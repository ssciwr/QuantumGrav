"""E0008: fit the E0006 scorer using a locked half generated-prefix cache."""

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
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parents[3]
MAIN = Path("/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav")
E0006 = HERE.parent / "E0006/run_experiment.py"
REPAIR = HERE / "repair.md"
E0006_SHA = "552eaf10a124d2bd1098f058ab3958de70515f1b13ff01013acd02c8a633ba26"
E0006_ARCHIVE_SHA = "265b2882ff2eef0cab34fcb2da17687a0a425f012e01a3f01b876baba07d620b"
PLAN_SHA = "1aac914e3db5e15196c2c6e3b6c3fc8f2bbd4ce8795aa3131f25a2e1541f733b"
LAUNCH_HEAD = "91589c28c3f995ceb5dbbd9bde0db3316af9c222"
CHECKPOINTS = {
    7: "95a43562ef69bbf80059c0edd7d2c986bfd7c80b5a684bc328750b1f033b2f0c",
    17: "a96051a7509415beebd91d94c3437b7ca27c0cc906aa61c1199c3bb91221a773",
}
REPLAY = {7: (0.41, 0.807808193378), 17: (0.43, 0.800860921852)}
OMITTED_WEIGHT = 0.25
GENERATOR_POLICY = "strict probability > threshold; descending parent order; block ancestors"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def load_e0006():
    assert digest(E0006) == E0006_SHA
    spec = importlib.util.spec_from_file_location("e0006_runner", E0006)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@torch.no_grad()
def full_base_logits(model, codes, threshold, forced_cover=None):
    """Independent explicit rollout; base logits are read before each current column."""
    n_graphs, atoms, _ = codes.shape
    assert atoms == 64
    output = codes.new_zeros((n_graphs, atoms, atoms))
    generated = torch.zeros((n_graphs, atoms, atoms), dtype=torch.bool)
    ancestors = torch.zeros_like(generated)
    residual = model.residual(codes)
    for b in range(n_graphs):
        states = [model.latent.expand(1, -1)]
        for t in range(1, atoms):
            previous = torch.stack(states, dim=1)
            logits = model.base.parent_logit_mlp(model.parent_inputs(previous, t)).squeeze(-1)
            output[b, :t, t] = logits[0]
            if forced_cover is None:
                proposals = (logits[0] + residual[b, :t, t]).sigmoid() > threshold
                chosen = torch.zeros(t, dtype=torch.bool)
                blocked = torch.zeros(t, dtype=torch.bool)
                for p in range(t - 1, -1, -1):
                    accept = proposals[p] & ~blocked[p]
                    chosen[p] = accept
                    if accept:
                        blocked |= ancestors[b, p, :t]
            else:
                # Verification-only gold-history path: current labels are read after logits.
                chosen = forced_cover[b, :t, t].clone()
            generated[b, :t, t] = chosen
            ancestors[b, t, :t] = chosen | (chosen[:, None] & ancestors[b, :t, :t]).any(0)
            if t < atoms - 1:
                states.append(model.next_state(chosen[None, :], previous))
    return output, generated


def cached_generated(cache, logits_by_graph):
    """Replace only frozen parent-logit source; retain the exact true data rows."""
    result = []
    for graph, (codes, parents, children, true_logits, targets) in enumerate(cache):
        generated_logits = logits_by_graph[graph, parents, children]
        assert generated_logits.shape == true_logits.shape
        result.append((codes, parents, children, generated_logits.detach(), targets.clone()))
    return result


def collate(cache, indices):
    rows = [cache[i] for i in indices]
    codes, parents, children, logits, targets = zip(*rows)
    batch = torch.arange(len(rows)).repeat_interleave(torch.tensor([len(row) for row in parents]))
    return torch.stack(codes), batch, *map(torch.cat, (parents, children, logits, targets))


def link_nll(model, data):
    codes, batch, parent, child, base_logits, targets = data
    from train import AtomAutoencoder
    residual = AtomAutoencoder.residual(model, codes)[batch, parent, child]
    residual = residual + model.pair_scores(codes, batch, parent, child)
    logits = base_logits + residual
    return logits.new_zeros(len(codes)).index_add(
        0, batch, F.softplus(-torch.where(targets, logits, -logits)))


@torch.no_grad()
def metrics_for(model, codes, target, threshold, metrics, pack, baseline):
    residual = model.residual(codes)
    prediction = __import__("evaluate_decoding").rollout(model, residual, threshold)
    scores = metrics(prediction.unsqueeze(1), target)
    valid = baseline.valid_cover(prediction)
    assert valid.all()
    return prediction, scores, valid


def registered_trace(seed):
    order = torch.Generator(device="cpu").manual_seed(seed)
    return [batch.tolist() for _ in range(60)
            for batch in torch.randperm(384, generator=order).split(32)]


def mixing_from_trace(trace, arm, changed_eligible, changed_omitted):
    entries = []
    for update, ids in enumerate(trace):
        use_generated = list(range(16)) if arm == "candidate" else []
        generated_ids = [ids[pos] for pos in use_generated]
        true_ids = [g for pos, g in enumerate(ids) if pos not in use_generated]
        entries.append({
            "generated_graphs": len(generated_ids), "true_graphs": len(true_ids),
            "generated_eligible_pairs": 0, "true_eligible_pairs": 0,
            "generated_omitted_pairs": 0, "true_omitted_pairs": 0,
            "generated_changed_pairs": sum(changed_eligible[g] + changed_omitted[g]
                                            for g in generated_ids),
        })
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-checkout", type=Path, default=MAIN)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume-fits", action="store_true",
                        help="reuse completed locked fit checkpoints and finish registered evaluation")
    args = parser.parse_args()
    output = args.output.resolve(strict=True)
    e0006 = load_e0006()
    e0004 = e0006.load_e0004()
    e0003 = e0004.load_e0003()
    baseline = e0003.load_baseline()
    e0002 = e0003.load_e0002()
    assert digest(HERE / "plan.md") == PLAN_SHA
    assert baseline.SPLIT_SHA == "6086f256266f92282f5d50e0fd09082d5052a8f0f15f2cd5f88d84bac9e64cc5"
    assert (e0002.EPOCHS, e0002.BATCH, e0002.LEARNING_RATE, e0002.CLIP) == (60, 32, 0.001, 10)
    b0000 = output.parents[1] / "B0000/attempt-01"
    prior_attempt = output.parent / "attempt-01"
    e0006_root = output.parents[1] / "E0006/attempt-01"
    e0006_manifest = e0006_root / "artifact-manifest.json"
    assert digest(e0006_manifest) == E0006_ARCHIVE_SHA
    e0006_archive = read(e0006_manifest)
    e0006_files = {x["path"]: x for x in e0006_archive["artifacts"]}
    e0006_summary_path = e0006_root / "summary.json"
    e6_summary_item = next(x for x in e0006_archive["artifacts"] if x["path"] == "summary.json")
    assert e0006_summary_path.stat().st_size == e6_summary_item["size_bytes"]
    assert digest(e0006_summary_path) == e6_summary_item["sha256"]
    e0006_summary = read(e0006_summary_path)
    b_manifest = b0000 / "artifact-manifest.json"
    assert digest(b_manifest) == e0003.ARCHIVE_SHA
    b_archive = read(b_manifest)
    b_files = {x["path"]: x for x in b_archive["artifacts"]}

    def verify(path, root, files):
        item = files[str(path.relative_to(root))]
        assert path.stat().st_size == item["size_bytes"]
        assert digest(path) == item["sha256"]
        return item["sha256"]

    historical = args.main_checkout / "analysis/atom_tables/autoencoder"
    sys.path.insert(0, str(historical))
    from evaluate_decoding import metrics, pack, rollout, tune
    from test_parent_scorer import NonlinearScorer, cache_likelihood, select_threshold
    from train import AtomAutoencoder, get_loader, initialize, prepare, verify_nll
    import QuantumGrav.models.autoregressive_decoder as decoder

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert digest(Path(decoder.__file__)) == baseline.DECODER_SHA
    b_results = b0000 / "results"
    b_cohort_sha = verify(b_results / "cohort.json", b0000, b_files)
    b_provenance = read(b_results / "manifest.json")
    verify(b_results / "manifest.json", b0000, b_files)
    historical_source = baseline.module_digests(args.main_checkout, Path("analysis"))
    assert historical_source == b_provenance["historical_source_sha256"]
    pilot = AUDIT / "experiments/minkowski64-pilot"
    folds, cohort = baseline.read_pilot(pilot)
    assert cohort == read(b_results / "cohort.json")
    assert len(folds["train"]) == 384 and len(folds["validation"]) == 64 and "test" not in folds
    prepared = {fold: prepare(cover) for fold, cover in folds.items()}
    train, dev = prepared["train"], prepared["validation"]
    ordered, omitted = e0003.omitted_pairs(*train[-2:])
    if (output / "cohort.json").exists():
        assert read(output / "cohort.json") == cohort
    else:
        baseline.write(output / "cohort.json", cohort)
    provenance = {
        "experiment": "E0008", "base_commit": "52a1de343c41207f9f5d7a8a296ad0b24e915789",
        "launch_head": LAUNCH_HEAD, "plan_sha256": PLAN_SHA,
        "repair_commit": "c3a69b2d558848d2672ae20202fdb4485746cb8b",
        "repair_sha256": digest(REPAIR),
        "attempt_01": {"provenance_sha256": digest(prior_attempt / "provenance.json"),
                       "run_log_sha256": digest(prior_attempt / "run.log"),
                       "artifact_manifest": "absent: execution stopped before sealing",
                       "source_runner_sha256": None,
                       "source_runner_sha256_unavailable_reason": "worker edited the assigned untracked runner after the failed run; command log did not record its content hash",
                       "retained_prior_assertion_log": True},
        "attempt_02_source_sha256": {name: digest(HERE / name) for name in
                                     ("plan.md", "repair.md", "run_experiment.py", "run_attempt.sh",
                                      "resume_attempt.sh", "seal.py")},
        "E0006_runner_sha256": E0006_SHA, "E0006_archive_manifest_sha256": E0006_ARCHIVE_SHA,
        "E0002_runner_sha256": e0003.E0002_SHA, "E0003_runner_sha256": e0004.E0003_SHA,
        "E0004_runner_sha256": e0006.E0004_SHA,
        "B0000_archive_manifest_sha256": e0003.ARCHIVE_SHA,
        "B0000_cohort_sha256": b_cohort_sha, "split_sha256": baseline.SPLIT_SHA,
        "historical_source_sha256": historical_source,
        "audit_decoder_sha256": baseline.DECODER_SHA,
        "audit_source_sha256": baseline.module_digests(AUDIT, Path("QuantumGravPy/src")),
        "pilot_metadata_sha256": {name: baseline.digest(pilot / name) for name in
                                   ("split.json", "seeds.json", "generate.jl", "generation-provenance.txt")},
        "python": sys.version, "python_executable": sys.executable, "platform": platform.platform(),
        "packages": {name: importlib.metadata.version(name) for name in
                     ("torch", "torch-geometric", "numpy", "PyYAML", "zarr", "jsonschema")},
        "settings": {"epochs": 60, "batch_size": 32, "learning_rate": 0.001,
                     "clip_norm": 10, "device": "cpu", "threads": 1,
                     "optimizer": "fresh Adam", "mixture": "first 16 generated, last 16 true per ordered batch",
                     "omitted_negative_weight": OMITTED_WEIGHT, "checkpoint": "earliest minimum development eligible NLL incl epoch 0",
                     "threshold_grid": [i / 100 for i in range(1, 100)],
                     "threshold_tie": "lowest threshold among exact max development mean F1",
                     "generated_policy": GENERATOR_POLICY},
        "inputs": {},
    }
    provenance_path = output / "provenance.json"
    if provenance_path.exists() and not args.resume_fits:
        raise FileExistsError(provenance_path)
    if provenance_path.exists() and args.resume_fits:
        prior = read(provenance_path)
        if prior != provenance and not (output / "provenance-pre-resume.json").exists():
            (output / "provenance-pre-resume.json").write_bytes(provenance_path.read_bytes())
    target = dev[-2]
    donors = torch.arange(len(target)).roll(1)
    assert (donors != torch.arange(len(target))).all() and len(donors.unique()) == len(target)
    swapped = target[donors]
    assert not torch.equal(target, swapped)
    contrasts = {
        "candidate_minus_E0006": (("candidate", "matched"), ("E0006", "matched")),
        "candidate_minus_control": (("candidate", "matched"), ("control", "matched")),
        "control_minus_E0006": (("control", "matched"), ("E0006", "matched")),
    }
    deltas = {name: [] for name in contrasts}
    summary = {"seeds": {}}
    started = time.perf_counter()
    Candidate = e0004.birth_gap_scorer(NonlinearScorer)

    for seed, checkpoint_sha in CHECKPOINTS.items():
        seed_dir = output / str(seed)
        seed_dir.mkdir(exist_ok=args.resume_fits)
        source_rel = f"{seed}/candidate/checkpoint.pt"
        source_path = e0006_root / source_rel
        assert verify(source_path, e0006_root, e0006_files) == checkpoint_sha
        e6seed = e0006_archive["input_provenance"]["inputs"][str(seed)]
        locked_threshold = e0006_summary["seeds"][str(seed)]["arms"]["candidate"]["threshold"]
        locked_f1 = e0006_summary["seeds"][str(seed)]["arms"]["candidate"]["validation_free_f1"]
        assert locked_threshold == REPLAY[seed][0] and abs(locked_f1 - REPLAY[seed][1]) <= 1e-6
        config = b_results / str(seed) / "decoder.yaml"
        config_sha = verify(config, b0000, b_files)
        assert config_sha == e6seed["decoder_yaml_sha256"]
        original_yaml = historical / "results" / str(seed) / "decoder.yaml"
        assert config_sha == baseline.digest(original_yaml)
        parsed = yaml.load(config.read_text(), Loader=get_loader())["decoder"]
        assert parsed["parent_birth_position"] and parsed["parent_step_context"]
        torch.manual_seed(seed)
        base, latent, _ = initialize(parsed, seed, baseline.ATOMS)

        def create_model():
            return Candidate(AtomAutoencoder(base, latent, 48, birth_only=False))

        checkpoint = torch.load(source_path, weights_only=True, map_location="cpu")
        source_state = checkpoint["model"]
        initial = create_model().eval()
        initial.load_state_dict(source_state)
        initial.requires_grad_(False)
        models = {arm: create_model().eval() for arm in ("candidate", "control")}
        for model in models.values():
            model.load_state_dict(source_state)
            assert all(torch.equal(value, source_state[name]) for name, value in model.state_dict().items())
        initial_codes = {fold: e0003.encode(initial, data) for fold, data in prepared.items()}
        true_cache = {fold: cache_likelihood(initial, data, initial_codes[fold], 32)
                      for fold, data in prepared.items()}
        all_pairs = cache_likelihood(initial, (*train[:-1], ordered), initial_codes["train"], 32)
        omitted_cache = []
        for graph, (codes, parents, children, logits, labels) in enumerate(all_pairs):
            keep = omitted[graph, parents, children]
            assert keep.sum() == omitted[graph].sum() and not labels[keep].any()
            omitted_cache.append((codes, parents[keep], children[keep], logits[keep], labels[keep]))
        # Generate once from fixed E0006 codes/model. No cover target is passed into this path.
        free_gen_logits, generated_cover = full_base_logits(initial, initial_codes["train"], locked_threshold)
        gen_eligible = cached_generated(true_cache["train"], free_gen_logits)
        gen_omitted = cached_generated(omitted_cache, free_gen_logits)
        # Independent equality check: forced gold histories reproduce the true-prefix cache exactly.
        gold_logits, _ = full_base_logits(initial, initial_codes["train"][:4],
                                          locked_threshold, train[-2][:4])
        for graph in range(4):
            c, p, ch, l, _ = true_cache["train"][graph]
            torch.testing.assert_close(gold_logits[graph, p, ch], l, rtol=1e-6, atol=1e-6)
        # The independent generated reducer agrees with the frozen incumbent's original free rollout.
        e6_prediction = rollout(initial, initial.residual(initial_codes["train"]), locked_threshold)
        assert torch.equal(generated_cover, e6_prediction)
        changed_eligible = [int((gen_eligible[i][3] != true_cache["train"][i][3]).sum()) for i in range(384)]
        changed_omitted = [int((gen_omitted[i][3] != omitted_cache[i][3]).sum()) for i in range(384)]
        assert sum(changed_eligible) + sum(changed_omitted) > 0
        assert all(torch.equal(gen_eligible[i][1], true_cache["train"][i][1]) and
                   torch.equal(gen_eligible[i][2], true_cache["train"][i][2]) and
                   torch.equal(gen_eligible[i][4], true_cache["train"][i][4]) for i in range(384))
        assert all(torch.equal(gen_omitted[i][1], omitted_cache[i][1]) and
                   torch.equal(gen_omitted[i][2], omitted_cache[i][2]) and
                   torch.equal(gen_omitted[i][4], omitted_cache[i][4]) for i in range(384))
        # Cache entries are detached and independently keyed to graph/parent/child and frozen inputs.
        for item in gen_eligible + gen_omitted:
            assert not item[3].requires_grad and torch.isfinite(item[3]).all()
        with torch.no_grad():
            rows = true_cache["validation"]
            codes, batch_index, p, ch, logits, labels = __import__("test_parent_scorer").collate(
                rows, list(range(len(dev[0]))))
            init_dev_nll = __import__("test_parent_scorer").link_nll(
                initial, (codes, batch_index, p, ch, logits, labels))
            assert abs(init_dev_nll.mean().item() - checkpoint["validation_nll"]) <= 1e-8
            init_pred = rollout(initial, initial.residual(initial_codes["validation"]), locked_threshold)
            assert abs(pack(metrics(init_pred.unsqueeze(1), target))["f1"] - REPLAY[seed][1]) <= 1e-6
            assert REPLAY[seed][0] == locked_threshold
            for model in models.values():
                assert torch.equal(e0003.encode(model, dev), initial_codes["validation"])
                assert torch.equal(rollout(model, model.residual(initial_codes["validation"]), locked_threshold),
                                   init_pred)

        provenance["inputs"][str(seed)] = {
            "source_checkpoint": str(source_path), "source_checkpoint_sha256": checkpoint_sha,
            "source_epoch": checkpoint["epoch"], "source_threshold": locked_threshold,
            "source_dev_f1": REPLAY[seed][1], "decoder_yaml_sha256": config_sha,
            "generated_history": {"source_checkpoint_sha256": checkpoint_sha,
                                  "threshold": locked_threshold, "policy": GENERATOR_POLICY,
                                  "fixed_code_sha256": hashlib.sha256(initial_codes["train"].numpy().tobytes()).hexdigest(),
                                  "generated_cover_sha256": hashlib.sha256(generated_cover.numpy().tobytes()).hexdigest(),
                                  "logits_sha256": hashlib.sha256(free_gen_logits.numpy().tobytes()).hexdigest(),
                                  "training_graphs": 384, "target_access": False,
                                  "changed_eligible_pairs_per_graph": changed_eligible,
                                  "changed_omitted_pairs_per_graph": changed_omitted,
                                  "total_changed_eligible_pairs": sum(changed_eligible),
                                  "total_changed_omitted_pairs": sum(changed_omitted),
                                  "gold_history_edge_check_graphs": 4, "gold_cache_logits_exact": True},
            "true_cache": {"fold_sizes": {"train": len(true_cache["train"]), "validation": len(true_cache["validation"])},
                           "keys": "fold, cohort fingerprint, checkpoint, decoder config, ordered graph, parent, child",
                           "free_rollout_access": False},
        }
        if not provenance_path.exists() or read(provenance_path) != provenance:
            baseline.write(provenance_path, provenance)

        def verify_cached(model, fold):
            data = prepared[fold]
            entries = true_cache[fold]
            errors, nlls = [], []
            all_indices = torch.arange(len(data[0]))
            batches = (all_indices,) if fold == "validation" else all_indices.split(32)
            for idx in batches:
                sub = [data_part[idx] for data_part in data]
                codes = e0003.encode(model, sub)
                batchdata = __import__("test_parent_scorer").collate(entries, idx.tolist())
                cached_value = __import__("test_parent_scorer").link_nll(model, (codes, *batchdata[1:]))
                original_value = model.nll(model.residual(codes), sub[-2], sub[-1])
                torch.testing.assert_close(cached_value, original_value, rtol=1e-6, atol=1e-6)
                errors.append((cached_value - original_value).abs().max().item())
                nlls.extend(original_value.tolist())
            return max(errors), nlls

        fit_info = {}
        for arm in ("candidate", "control"):
            model = models[arm]
            mixing_trace = []

            def train_batch(current, indices, _joint):
                codes = current.encode(*(part[indices] for part in train[:3]))
                assert codes.shape == (32, 64, 16) and codes.dtype == torch.float32
                idx = indices.tolist()
                gen_mask = [arm == "candidate" and pos < 16 for pos in range(len(idx))]
                eligible_rows = [gen_eligible[g] if gen_mask[pos] else true_cache["train"][g]
                                 for pos, g in enumerate(idx)]
                omitted_rows = [gen_omitted[g] if gen_mask[pos] else omitted_cache[g]
                                for pos, g in enumerate(idx)]
                # Every chosen cache has identical original links, targets, eligibility, and weights.
                for pos, g in enumerate(idx):
                    for selected, original in ((eligible_rows[pos], true_cache["train"][g]),
                                               (omitted_rows[pos], omitted_cache[g])):
                        assert torch.equal(selected[1], original[1]) and torch.equal(selected[2], original[2])
                        assert torch.equal(selected[4], original[4])
                eligible = __import__("test_parent_scorer").collate(eligible_rows, list(range(32)))
                negative = __import__("test_parent_scorer").collate(omitted_rows, list(range(32)))
                eligible = (codes, *eligible[1:])
                negative = (codes, *negative[1:])
                assert not negative[-1].any()
                mix = {"generated_graphs": sum(gen_mask), "true_graphs": len(idx) - sum(gen_mask),
                       "generated_eligible_pairs": sum(len(eligible_rows[p][1]) for p in range(32) if gen_mask[p]),
                       "true_eligible_pairs": sum(len(eligible_rows[p][1]) for p in range(32) if not gen_mask[p]),
                       "generated_omitted_pairs": sum(len(omitted_rows[p][1]) for p in range(32) if gen_mask[p]),
                       "true_omitted_pairs": sum(len(omitted_rows[p][1]) for p in range(32) if not gen_mask[p]),
                       "generated_changed_pairs": sum(changed_eligible[g] + changed_omitted[g]
                                                       for p, g in enumerate(idx) if gen_mask[p])}
                mixing_trace.append(mix)
                assert mix["generated_graphs"] == (16 if arm == "candidate" else 0)
                assert mix["true_graphs"] == (16 if arm == "candidate" else 32)
                return __import__("test_parent_scorer").link_nll(current, eligible) + OMITTED_WEIGHT * \
                    __import__("test_parent_scorer").link_nll(current, negative)

            def validation_loss(current, _joint):
                # The frozen cache supplies only parent logits/masks/labels. Encoder codes
                # must follow the current candidate exactly as in the original batched NLL.
                codes = e0003.encode(current, dev)
                cached_rows = __import__("test_parent_scorer").collate(
                    true_cache["validation"], list(range(64)))
                return __import__("test_parent_scorer").link_nll(
                    current, (codes, *cached_rows[1:])).mean()

            if arm == "candidate":
                # Compare the callback with an uncached original batched NLL and show that
                # stale source codes would fail when the in-memory encoder is perturbed.
                initial_callback = validation_loss(model, True)
                initial_original = model.nll(model.residual(e0003.encode(model, dev)), dev[-2], dev[-1]).mean()
                torch.testing.assert_close(initial_callback, initial_original, rtol=1e-6, atol=1e-6)
                frozen_rows = __import__("test_parent_scorer").collate(
                    true_cache["validation"], list(range(64)))
                stale_callback = __import__("test_parent_scorer").link_nll(model, frozen_rows).mean()
                source_state_copy = {name: value.clone() for name, value in source_state.items()}
                perturbed = False
                with torch.no_grad():
                    for name, parameter in model.named_parameters():
                        if name.startswith(e0002.ENCODER) and parameter.numel():
                            parameter.view(-1)[0].add_(0.25)
                            perturbed = True
                            break
                assert perturbed
                perturbed_codes = e0003.encode(model, dev)
                assert not torch.equal(perturbed_codes, initial_codes["validation"])
                perturbed_callback = validation_loss(model, True)
                perturbed_original = model.nll(model.residual(perturbed_codes), dev[-2], dev[-1]).mean()
                torch.testing.assert_close(perturbed_callback, perturbed_original, rtol=1e-6, atol=1e-6)
                assert abs((perturbed_callback - stale_callback).item()) > 1e-6
                model.load_state_dict(source_state_copy)
                assert all(torch.equal(value, source_state[name])
                           for name, value in model.state_dict().items())
                assert torch.equal(e0003.encode(model, dev), initial_codes["validation"])
                validation_callback_check = {
                    "initial_cache_vs_uncached_original_max_abs": abs((initial_callback - initial_original).item()),
                    "perturbed_cache_vs_uncached_original_max_abs": abs((perturbed_callback - perturbed_original).item()),
                    "stale_codes_detected": True, "perturbed_encoder_restored_exactly": True,
                }
            else:
                validation_callback_check = {"validated_against_candidate_before_fit": True}

            directory = seed_dir / arm
            directory.mkdir(exist_ok=args.resume_fits)
            model.load_state_dict(source_state)
            existing_checkpoint = directory / "checkpoint.pt"
            if args.resume_fits and existing_checkpoint.exists():
                # The fit completed in the preceding process; do not repeat any optimizer step.
                saved = torch.load(existing_checkpoint, weights_only=True, map_location="cpu")
                model.load_state_dict(saved["model"])
                trace = registered_trace(seed)
                assert len(trace) == 720
                fit_stat = (directory / "learning_curve.csv").stat()
                fit_elapsed = max(0.0, fit_stat.st_mtime - fit_stat.st_birthtime)
                info = {"epoch": saved["epoch"], "validation_nll": saved["validation_nll"],
                        "fit_seconds": fit_elapsed, "fit_seconds_source": "learning curve create-to-last-write proxy",
                        "optimizer_steps": 720, "checkpoint": str(existing_checkpoint),
                        "checkpoint_sha256": digest(existing_checkpoint), "resumed_without_refit": True}
                mixing_trace = mixing_from_trace(trace, arm, changed_eligible, changed_omitted)
                # Reconstruct pair presentations exactly from each registered update order.
                for mix, ids in zip(mixing_trace, trace):
                    generated_ids = ids[:16] if arm == "candidate" else []
                    true_ids = ids[16:] if arm == "candidate" else ids
                    mix["generated_eligible_pairs"] = sum(len(gen_eligible[g][1]) for g in generated_ids)
                    mix["true_eligible_pairs"] = sum(len(true_cache["train"][g][1]) for g in true_ids)
                    mix["generated_omitted_pairs"] = sum(len(gen_omitted[g][1]) for g in generated_ids)
                    mix["true_omitted_pairs"] = sum(len(omitted_cache[g][1]) for g in true_ids)
            else:
                print(f"Seed {seed} fitting {arm}", flush=True)
                info, trace = e0002.fit(model, "joint", seed, train_batch, validation_loss,
                                        directory, source_state)
                assert info["optimizer_steps"] == 720
            if arm == "candidate":
                candidate_trace = trace
            else:
                assert trace == candidate_trace
            assert len(mixing_trace) == 720
            assert all(x["generated_graphs"] == 16 and x["true_graphs"] == 16 for x in mixing_trace) == (arm == "candidate")
            # Fit runner trace includes each update's permutation; compare directly to frozen E0006.
            ref_order_path = e0006_root / str(seed) / "executed_update_order.json"
            verify(ref_order_path, e0006_root, e0006_files)
            assert trace == read(ref_order_path)["candidate"]
            info["actual_mixing"] = {
                "updates": len(mixing_trace), "generated_graph_appearances": sum(x["generated_graphs"] for x in mixing_trace),
                "true_graph_appearances": sum(x["true_graphs"] for x in mixing_trace),
                "generated_eligible_pair_presentations": sum(x["generated_eligible_pairs"] for x in mixing_trace),
                "true_eligible_pair_presentations": sum(x["true_eligible_pairs"] for x in mixing_trace),
                "generated_omitted_pair_presentations": sum(x["generated_omitted_pairs"] for x in mixing_trace),
                "true_omitted_pair_presentations": sum(x["true_omitted_pairs"] for x in mixing_trace),
                "generated_changed_pair_presentations": sum(x["generated_changed_pairs"] for x in mixing_trace),
                "per_update": mixing_trace,
            }
            info["trace_matches_candidate_and_E0006"] = True
            fit_info[arm] = info
            info["validation_callback_check"] = validation_callback_check
            mixing_path = directory / "mixing.json"
            if mixing_path.exists():
                assert read(mixing_path) == info["actual_mixing"]
            else:
                baseline.write(mixing_path, info["actual_mixing"])
        order_path = seed_dir / "executed_update_order.json"
        order_record = {
            "candidate": candidate_trace, "control": candidate_trace,
            "order_equal": True, "matches_E0006_candidate": True}
        if order_path.exists():
            assert read(order_path) == order_record
        else:
            baseline.write(order_path, order_record)
        # Evaluate both continuations and the untouched E0006 checkpoint on the same dev fold.
        arm_models = {**models, "E0006": initial}
        e6dir = seed_dir / "E0006"
        e6dir.mkdir(exist_ok=args.resume_fits)
        arm_rows = [{"sample_id": row["sample_id"]} for row in cohort["validation"]]
        arm_summary = {}
        for arm, model in arm_models.items():
            model.eval().requires_grad_(False)
            train_err, _ = verify_cached(model, "train")
            dev_err, dev_nll = verify_cached(model, "validation")
            err = {"train": train_err, "validation": dev_err}
            verify_nll(model, train)
            verify_nll(model, dev)
            codes = e0003.encode(model, dev)
            if arm == "E0006":
                threshold, selected_f1 = locked_threshold, locked_f1
                _, scores, valid = metrics_for(model, codes, target, threshold, metrics, pack, baseline)
                assert abs(pack(scores)["f1"] - selected_f1) <= 1e-6
                selection = {"threshold": threshold, "validation_free_f1": selected_f1}
                info = {"epoch": checkpoint["epoch"], "validation_nll": checkpoint["validation_nll"],
                        "checkpoint": str(source_path), "checkpoint_sha256": checkpoint_sha, "fit_seconds": 0.0}
                directory = e6dir
            else:
                info = fit_info[arm]
                sweep_path = seed_dir / arm / "validation_sweep.json"
                if sweep_path.exists():
                    saved_sweep = read(sweep_path)
                    recomputed, selected_threshold = tune(model, model.residual(codes), target)
                    assert saved_sweep["selected_threshold"] == selected_threshold
                    assert saved_sweep["free_greedy"] == recomputed
                    selected_row = next(row for row in recomputed if row["threshold"] == selected_threshold)
                    selection = {"threshold": selected_threshold,
                                 "validation_free_f1": selected_row["f1"],
                                 "sweep_reused_and_recomputed_exactly": True}
                else:
                    selection = select_threshold(model, codes, target, seed_dir / arm)
                threshold = selection["threshold"]
                validation_mean = sum(dev_nll) / len(dev_nll)
                validation_delta = abs(validation_mean - info["validation_nll"])
                validation_tolerance = max(1e-6, abs(info["validation_nll"]) * 1e-5)
                assert validation_delta <= validation_tolerance, (validation_delta, validation_tolerance)
                info["selected_validation_original_nll"] = validation_mean
                info["selected_validation_cached_original_abs_delta"] = validation_delta
                info["selected_validation_cache_tolerance"] = validation_tolerance
                print(f"Seed {seed} {arm} selected-cache/original NLL delta {validation_delta:.9g} "
                      f"(tol {validation_tolerance:.9g})", flush=True)
                reloaded = create_model().eval().requires_grad_(False)
                saved = torch.load(info["checkpoint"], weights_only=True, map_location="cpu")
                reloaded.load_state_dict(saved["model"])
                reloaded_codes = e0003.encode(reloaded, dev)
                assert torch.equal(reloaded_codes, codes)
                pred, scores, valid = metrics_for(model, codes, target, threshold, metrics, pack, baseline)
                repred = rollout(reloaded, reloaded.residual(reloaded_codes), threshold)
                assert torch.equal(pred, repred)
            predictions = {}
            conditions = {}
            for condition, condition_codes in (("matched", codes), ("shuffled", codes[donors])):
                def score_targets(scoring_target):
                    prediction = rollout(model, model.residual(condition_codes), threshold)
                    return prediction, metrics(prediction.unsqueeze(1), scoring_target)
                pred, score = score_targets(target)
                altered_pred, altered_score = score_targets(swapped)
                assert torch.equal(pred, altered_pred) and not torch.equal(score["f1"], altered_score["f1"])
                valid = baseline.valid_cover(pred)
                assert valid.all()
                nll = model.nll(model.residual(condition_codes), dev[-2], dev[-1])
                conditions[condition] = {**pack(score), "valid_ordered_covers": int(valid.sum()),
                                         "mean_teacher_forced_link_nll": nll.double().mean().item(),
                                         "target_swap_predictions_exact": True}
                predictions[condition] = pred
                torch.save(pred, directory / f"{condition}_cover.pt")
                for i, row in enumerate(arm_rows):
                    row.setdefault(arm, {})[condition] = {
                        **{metric: values[i, 0].item() for metric, values in score.items()},
                        "teacher_forced_link_nll": nll[i].item(), "valid_ordered_cover": bool(valid[i]),
                    }
            conditions["donor_rotation"] = donors.tolist()
            timings = []
            for _ in range(5):
                tick = time.perf_counter()
                rollout(model, model.residual(e0003.encode(model, dev)), threshold)
                timings.append(time.perf_counter() - tick)
            info.update(selection)
            info.update({"cached_vs_original_nll_max_abs": err, "sequential_nll_verified": True,
                         "fresh_checkpoint_reload_exact": True,
                         "conditions": conditions, "warmed_inference_seconds": timings,
                         "median_warmed_inference_seconds": median(timings)})
            arm_summary[arm] = info
        for name, ((a, ac), (b, bc)) in contrasts.items():
            deltas[name].append([row[a][ac]["f1"] - row[b][bc]["f1"] for row in arm_rows])
        baseline.write(seed_dir / "per_graph.json", arm_rows)
        summary["seeds"][str(seed)] = {"arms": arm_summary,
                                       "checks": {"initial_weights_and_predictions_exact": True,
                                                  "update_order_candidate_control_E0006_exact": True,
                                                  "base_global_latent_frozen": True,
                                                  "train_nll_cache_original_verified": True,
                                                  "development_nll_cache_original_verified": True,
                                                  "generated_logits_gold_history_edge_exact": True,
                                                  "generated_prefix_target_independent": True,
                                                  "eligibility_targets_and_weights_identical": True,
                                                  "all_covers_valid": True}}
        baseline.write(output / "summary.json", summary)

    summary["paired"] = {name: baseline.bootstrap(values) for name, values in deltas.items()}
    primary = summary["paired"]["candidate_minus_E0006"]
    summary["qualifies"] = (primary["mean_delta"] >= 0.005 and min(primary["seed_deltas"].values()) > 0
                            and primary["interval_95"][0] > 0)
    summary["evaluation_and_fitting_seconds"] = time.perf_counter() - started
    baseline.write(output / "summary.json", summary)


if __name__ == "__main__":
    main()
