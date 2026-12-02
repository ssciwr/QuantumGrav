"""Reproduce the two B0000 scorers on the original training and development folds."""

import argparse
import copy
import hashlib
import importlib.metadata
import json
import os
import platform
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ATOMS = 64
FOLDS = {"train": 384, "validation": 64}
SPLIT_SHA = "6086f256266f92282f5d50e0fd09082d5052a8f0f15f2cd5f88d84bac9e64cc5"
LINKS_SHA = "f58c4da5a7927d52687af17dd1176b40a7bf79efa80e567b3d7f45854ff3cb35"
DECODER_SHA = "6a7163ac8a67addab4b3be40f216f6402eb65a4dfb4fd8f7f0603b6be4f10abf"
REFERENCES = {
    7: {"dot_product": (106, 0.39, 0.7095332080), "mlp_residual": (120, 0.44, 0.7600283753)},
    17: {"dot_product": (97, 0.46, 0.6880024988), "mlp_residual": (118, 0.50, 0.7536140904)},
}
BASE_SHA = {
    7: "febe52b4088b09dba3f75a42b3df38dedede65034610b4f4c4b0dd571ce15ba5",
    17: "7504f53f69c8d88dc2071edbcbfa8aa3b449e4646adfbc6d5e465fd6bb7aac7e",
}
BOOTSTRAP_SEED = 20261202
RESAMPLES = 10_000


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, contents):
    path.write_text(json.dumps(contents, indent=2, allow_nan=False) + "\n")


def valid_cover(cover):
    """Check that no directed edge is implied by a longer path."""
    ordered = ~cover.tril().any(dim=(-2, -1))
    reachable = cover.clone()
    redundant = torch.zeros(len(cover), dtype=torch.bool)
    for intermediate in range(ATOMS):
        via = reachable[:, :, intermediate, None] & reachable[:, None, intermediate, :]
        redundant |= (cover & via).any(dim=(-2, -1))
        reachable |= via
    return ordered & ~redundant


def read_pilot(pilot):
    split_path = pilot / "split.json"
    assert digest(split_path) == SPLIT_SHA
    split = json.loads(split_path.read_bytes())
    seeds = json.loads((pilot / "seeds.json").read_bytes())
    assert split["seed"] == seeds["split"] == 109
    assert split["schema"] == "qg-reconstruction-split-v1"
    assert split["ordering"] == "topological-stored-row-tiebreak"
    assert LINKS_SHA in (pilot / "generation-provenance.txt").read_text()
    assert len(split["samples"]) == 512
    all_ids = [sid for fold in (*FOLDS, "test") for sid in split["splits"][fold]]
    assert len(all_ids) == len(set(all_ids)) == 512
    assert set(all_ids) == set(split["samples"])

    rows = {}
    allowed = {}
    for fold, count in FOLDS.items():
        ids = split["splits"][fold]
        assert len(ids) == count
        rows[fold] = []
        for sid in ids:
            sample = split["samples"][sid]
            index = sample["sample_index"]
            rng_seed = sample["source"]["rng_seed"]
            assert 0 <= index < 512 and index not in allowed
            assert sid == f"{sample['store']}#{index}"
            assert Path(sample["store"]).name == "sprinklings.zarr"
            assert rng_seed == seeds["sprinkling_seeds"][index] == 64001 + index
            assert sample["atom_count"] == ATOMS
            assert sample["source"]["generator_family"] == "1+1D Minkowski causal diamond"
            row = {
                "sample_id": sid, "sample_index": index, "source_group": rng_seed,
                "source_rng_seed": rng_seed, "ordered_cover_sha256": sample["ordered_cover_sha256"],
            }
            rows[fold].append(row)
            allowed[index] = row
    assert len({row["source_group"] for row in allowed.values()}) == len(allowed)

    # Read each length header with pread. Skip byte ranges for all excluded
    # graphs without reading their edge payloads or opening any Zarr chunks.
    links = pilot / "links.bin"
    covers = {}
    with links.open("rb", buffering=0) as stream:
        fd = stream.fileno()
        header = os.pread(fd, 12, 0)
        assert struct.unpack("<iii", header) == (512, ATOMS, 64000)
        file_size = os.fstat(fd).st_size
        offset = 12
        for index in range(512):
            edge_count, = struct.unpack("<i", os.pread(fd, 4, offset))
            assert 0 <= edge_count <= (ATOMS * (ATOMS - 1)) // 2
            offset += 4
            payload_size = 8 * edge_count
            assert offset + payload_size <= file_size
            if index in allowed:
                payload = os.pread(fd, payload_size, offset)
                assert len(payload) == payload_size
                edges = sorted(struct.iter_unpack("<ii", payload))
                assert len(set(edges)) == edge_count
                assert all(0 <= u < v < ATOMS for u, v in edges)
                fingerprint = hashlib.sha256(f"{ATOMS}:".encode())
                cover = torch.zeros(ATOMS, ATOMS, dtype=torch.bool)
                for parent, child in edges:
                    cover[parent, child] = True
                    fingerprint.update(f"{parent},{child};".encode())
                assert fingerprint.hexdigest() == allowed[index]["ordered_cover_sha256"]
                allowed[index]["packed_edges_sha256"] = hashlib.sha256(payload).hexdigest()
                covers[index] = cover
            offset += payload_size
        assert offset == file_size
    assert set(covers) == set(allowed)
    assert len({row["ordered_cover_sha256"] for row in allowed.values()}) == len(allowed)
    batches = {
        fold: torch.stack([covers[row["sample_index"]] for row in fold_rows])
        for fold, fold_rows in rows.items()
    }
    assert all(valid_cover(cover).all() for cover in batches.values())
    return batches, rows


def bootstrap(seed_diffs):
    by_seed = np.array(seed_diffs, dtype=np.float64)
    paired = by_seed.mean(axis=0)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sample = rng.integers(len(paired), size=(RESAMPLES, len(paired)))
    return {
        "seed_deltas": dict(zip(map(str, BASE_SHA), by_seed.mean(axis=1).tolist(), strict=True)),
        "mean_delta": paired.mean().item(),
        "interval_95": np.percentile(paired[sample].mean(axis=1), [2.5, 97.5]).tolist(),
        "seed": BOOTSTRAP_SEED, "resamples": RESAMPLES, "units": len(paired),
    }


def module_digests(root, prefix):
    result = {}
    for module in list(sys.modules.values()):
        origin = getattr(module, "__file__", None)
        if origin is None:
            continue
        path = Path(origin).resolve()
        if path.is_file() and path.is_relative_to(root / prefix):
            result[str(path.relative_to(root))] = digest(path)
    return dict(sorted(result.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-checkout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    audit = Path(__file__).resolve().parents[3]
    main_checkout = args.main_checkout.resolve()
    historical = main_checkout / "analysis/atom_tables/autoencoder"
    sys.path.insert(0, str(historical))
    from evaluate_decoding import metrics, pack, rollout
    from test_parent_scorer import NonlinearScorer, cache_likelihood, collate, fit, link_nll, select_threshold
    from train import AtomAutoencoder, get_loader, initialize, prepare, verify_nll
    import QuantumGrav.models.autoregressive_decoder as original_decoder

    assert digest(Path(original_decoder.__file__)) == DECODER_SHA
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    pilot = audit / "experiments/minkowski64-pilot"
    covers, members = read_pilot(pilot)
    prepared = {fold: prepare(cover) for fold, cover in covers.items()}
    manifest = {
        "audit_base": "5690f1ebb421f1ff87aeab1f3514d949d8886786",
        "audit_source_sha256": module_digests(audit, Path("QuantumGravPy/src")),
        "historical_source_sha256": module_digests(main_checkout, Path("analysis")),
        "runner_sha256": digest(Path(__file__)),
        "environment": {
            "python": sys.version, "platform": platform.platform(),
            "packages": {name: importlib.metadata.version(name) for name in
                         ("torch", "torch-geometric", "numpy", "PyYAML", "zarr", "jsonschema")},
            "device": "cpu", "threads": torch.get_num_threads(),
            "interop_threads": torch.get_num_interop_threads(),
            "deterministic": torch.are_deterministic_algorithms_enabled(),
        },
        "pilot_metadata_sha256": {name: digest(pilot / name) for name in
                                  ("split.json", "seeds.json", "generate.jl", "generation-provenance.txt")},
        "links_bin_sha256_recorded_in_generator_provenance": LINKS_SHA,
        "links_bin_verification": "384 train and 64 development decoded and checked against split fingerprints. "
                                  "Whole-file hash inherited because hashing would read excluded payloads.",
        "split_schema": "qg-reconstruction-split-v1", "split_seed": 109,
        "ordering": "topological-stored-row-tiebreak",
        "generator": "CausalSets.jl 1.0.1, Xoshiro, 1+1D Minkowski causal diamond",
        "isomorphism_check": "Exact ordered covers only. No unlabeled graph isomorphism search.",
        "runs": {},
    }
    write(output / "cohort.json", members)

    start = time.perf_counter()
    summary = {}
    paired_differences, shuffle_differences = [], []
    for seed, source_sha in BASE_SHA.items():
        seed_dir = output / str(seed)
        seed_dir.mkdir()
        original = historical / "results" / str(seed)
        expected = {
            "seed": seed, "epochs": 120, "batch_size": 32, "learning_rate": 0.003,
            "gradient_clip_norm": 10, "hidden_width": 48, "code_width": 16,
            "query_key_width": 16, "split_sha256": SPLIT_SHA,
        }
        original_settings = json.loads((original / "settings.json").read_text())
        assert {key: original_settings[key] for key in expected} == expected
        assert digest(original / "split.json") == SPLIT_SHA
        archived_ids = json.loads((original / "ordered_fold_ids.json").read_text())
        assert all([row["sample_id"] for row in members[fold]] == archived_ids[fold] for fold in FOLDS)
        source_path = original / "full/checkpoint.pt"
        assert digest(source_path) == source_sha
        decoder_text = (original / "decoder.yaml").read_text()
        (seed_dir / "decoder.yaml").write_text(decoder_text)
        decoder_config = yaml.load(decoder_text, Loader=get_loader())["decoder"]
        assert decoder_config["parent_birth_position"] is True
        assert decoder_config["parent_step_context"] is True
        base, latent, _ = initialize(decoder_config, seed, ATOMS)
        source = AtomAutoencoder(base, latent, expected["hidden_width"], birth_only=False)
        archived = torch.load(source_path, weights_only=True, map_location="cpu")
        source.load_state_dict(archived["model"])
        source.eval()
        torch.manual_seed(seed)
        models = {"dot_product": copy.deepcopy(source), "mlp_residual": NonlinearScorer(source)}
        train_codes = original / "full/train_codes.pt"
        with torch.no_grad():
            codes = {fold: source.encode(*data[:3]) for fold, data in prepared.items()}
            assert torch.equal(codes["train"], torch.load(train_codes, weights_only=True, map_location="cpu"))
            for code in codes.values():
                assert code.shape[1:] == (64, 16) and code.dtype == torch.float32
                initial = source.residual(code)
                assert all(torch.equal(initial, model.residual(code)) for model in models.values())
        manifest["runs"][str(seed)] = {
            "settings": expected, "source_epoch": archived["epoch"],
            "historical_input_sha256": {str((original / name).relative_to(main_checkout)): digest(original / name)
                                        for name in ("settings.json", "decoder.yaml", "split.json",
                                                     "ordered_fold_ids.json", "full/checkpoint.pt",
                                                     "full/train_codes.pt")},
            "equal_initial_residuals_train_and_development": True, "archived_train_codes_equal": True,
        }
        write(output / "manifest.json", manifest)
        cached = {fold: cache_likelihood(source, data, codes[fold], expected["batch_size"])
                  for fold, data in prepared.items()}
        development = collate(cached["validation"], list(range(FOLDS["validation"])))
        print(f"Seed {seed} verified cohort, archive, equal scores and likelihood cache", flush=True)
        if args.check_only:
            continue
        summary[str(seed)] = {}
        dev_cover, dev_eligible = prepared["validation"][-2:]
        dev_codes = codes["validation"]
        graph_rows = [{"sample_id": row["sample_id"]} for row in members["validation"]]
        for arm, model in models.items():
            arm_start = time.perf_counter()
            arm_dir = seed_dir / arm
            arm_dir.mkdir()
            write(arm_dir / "settings.json", {
                **expected, "arm": arm, "device": "cpu", "threads": 1, "deterministic": True,
                "optimizer": "Adam", "optimizer_state": "fresh",
                "minibatch_order": "Each arm resets a CPU Generator to its training seed and uses "
                                   "one randperm of the train fold per epoch",
                "trainable": ["query", "key", "mlp"] if arm == "mlp_residual" else ["query", "key"],
                "mlp": {"inputs": ["child", "parent", "child * parent"], "width": 32,
                        "activation": "tanh", "output_initialization": "zeros"}
                if arm == "mlp_residual" else None,
                "checkpoint_selection": "minimum mean summed development link NLL, earliest ties",
                "threshold_selection": "maximum mean development free ordered cover-link F1, lowest ties",
                "threshold_grid": [n / 100 for n in range(1, 100)],
            })
            fit_start = time.perf_counter()
            selection = fit(model, cached["train"], development, expected, arm_dir)
            fit_seconds = time.perf_counter() - fit_start
            assert all(torch.equal(weight, archived["model"][name])
                       for name, weight in model.state_dict().items()
                       if not name.startswith(("query.", "key.", "mlp.")))
            verify_nll(model, prepared["validation"])
            with torch.no_grad():
                assert torch.equal(dev_codes, model.encode(*prepared["validation"][:3]))
                residual = model.residual(dev_codes)
                nll = model.nll(residual, dev_cover, dev_eligible)
                cache_nll = link_nll(model, development)
                torch.testing.assert_close(cache_nll, nll)
                selection.update(select_threshold(model, dev_codes, dev_cover, arm_dir))
                threshold = selection["threshold"]
                rollout_start = time.perf_counter()
                prediction = rollout(model, residual, threshold)
                rollout_seconds = time.perf_counter() - rollout_start

                def score_targets(target):
                    generated = rollout(model, residual, threshold)
                    return generated, metrics(generated.unsqueeze(1), target)

                _, scores = score_targets(dev_cover)
                altered = dev_cover.roll(1, dims=0)
                assert not torch.equal(dev_cover, altered)
                rescored, altered_scores = score_targets(altered)
                assert torch.equal(prediction, rescored)
                assert not torch.equal(scores["f1"], altered_scores["f1"])
                valid = valid_cover(prediction)
                assert valid.all()
                matched = pack(scores)
                assert selection["validation_free_f1"] == matched["f1"]
                for i, row in enumerate(graph_rows):
                    row[arm] = {name: values[i, 0].item() for name, values in scores.items()}
                    row[arm].update(link_nll=nll[i].item(), valid_ordered_cover=valid[i].item())

                if arm == "mlp_residual":
                    donors = torch.arange(len(dev_codes)).roll(1)
                    assert (donors != torch.arange(len(dev_codes))).all() and len(donors.unique()) == len(donors)
                    swapped = rollout(model, model.residual(dev_codes[donors]), threshold)
                    swap_valid = valid_cover(swapped)
                    assert swap_valid.all()
                    swap_scores = metrics(swapped.unsqueeze(1), dev_cover)
                    for i, row in enumerate(graph_rows):
                        row["shuffled"] = {name: vals[i, 0].item() for name, vals in swap_scores.items()}
                        row["shuffled"].update(valid_ordered_cover=swap_valid[i].item(),
                                               donor_id=graph_rows[donors[i]]["sample_id"])
                    summary[str(seed)]["shuffled"] = {**pack(swap_scores), "threshold": threshold,
                                                     "valid_ordered_covers": int(swap_valid.sum())}
            epoch, threshold_ref, f1 = REFERENCES[seed][arm]
            summary[str(seed)][arm] = {
                **selection, **matched, "mean_original_link_nll": nll.double().mean().item(),
                "cache_vs_batched_original_max_abs_nll": (cache_nll - nll).abs().max().item(),
                "reference_nll_verified": True,
                "targets_changed_prediction_identical": True,
                "valid_ordered_covers": int(valid.sum()),
                "fit_seconds": fit_seconds, "matched_rollout_seconds": rollout_seconds,
                "total_arm_seconds": time.perf_counter() - arm_start,
                "reference_agrees": selection["epoch"] == epoch and threshold == threshold_ref
                                    and abs(matched["f1"] - f1) <= 1e-6,
                "checkpoint": str((arm_dir / "checkpoint.pt").relative_to(output)),
                "checkpoint_sha256": digest(arm_dir / "checkpoint.pt"),
            }
            print(f"Seed {seed} {arm} selected epoch {selection['epoch']}, threshold {threshold}, "
                  f"F1 {matched['f1']:.10f}", flush=True)
            write(output / "summary.json", summary)
        write(seed_dir / "per_graph.json", graph_rows)
        paired_differences.append([row["mlp_residual"]["f1"] - row["dot_product"]["f1"] for row in graph_rows])
        shuffle_differences.append([row["mlp_residual"]["f1"] - row["shuffled"]["f1"] for row in graph_rows])

    if not args.check_only:
        summary["nonlinear_minus_dot_product"] = bootstrap(paired_differences)
        summary["nonlinear_matched_minus_shuffled"] = bootstrap(shuffle_differences)
        summary["total_seconds"] = time.perf_counter() - start
        write(output / "summary.json", summary)


if __name__ == "__main__":
    main()
