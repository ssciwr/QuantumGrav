"""Run one arm and seed of the Minkowski pilot's cover-link comparison."""

import argparse
import hashlib
import json
import logging
import platform
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch_geometric
import yaml
import zarr
from torch_geometric.data import Batch

from QuantumGrav.config_utils import get_loader
from QuantumGrav.evaluate import DefaultValidator
from QuantumGrav.models import CausalSetAutoencoder, LinearSequential
from QuantumGrav.models.causal_set_autoencoder import (
    apply_autoencoder_score,
    evaluate_graph_nll,
    train_graph_nll,
)
from QuantumGrav.reconstruction_data import (
    ReconstructionDataset,
    _closure_and_covers,
    batch_to_link_targets,
    ordered_link_depths,
)
from QuantumGrav.reconstruction_evaluation import (
    DensityBaseline,
    _compare_reconstruction,
    _matrix,
    _prf,
    _ReconstructionSummary,
)
from QuantumGrav.reconstruction_splits import replay_reconstruction_split
from QuantumGrav.train import Trainer

WORK = Path(__file__).resolve().parent
REPO = WORK.parents[1]
PILOT = WORK.parent / "minkowski64-pilot"


def prepare_dataset(config):
    manifest_path = PILOT / "split.json"
    manifest_bytes = manifest_path.read_bytes()
    dataset = ReconstructionDataset(
        [PILOT / "sprinklings.zarr"], WORK / "loader",
        encoder_connectivity=config["encoder_connectivity"],
    )
    # The pilot manifest hashes the original features. Verify it before replacing x.
    splits = tuple(list(fold) for fold in replay_reconstruction_split(
        dataset, json.loads(manifest_bytes),
    ))
    if tuple(map(len, splits)) != (384, 64, 64):
        raise ValueError("The original pilot must have 384/64/64 samples.")
    for fold in splits:
        for graph in fold:
            if graph.num_nodes != 64 or not torch.equal(graph.edge_index, graph.link_edge_index):
                raise ValueError("Expected 64 atoms and cover-link encoder connectivity.")
            if config["node_features"]:
                cover = torch.zeros((graph.num_nodes, graph.num_nodes), dtype=torch.bool)
                cover[tuple(graph.link_edge_index)] = True
                past, future = ordered_link_depths(cover)
                graph.x = torch.stack(
                    (cover.sum(0), cover.sum(1), past, future), dim=1,
                ).to(graph.x.dtype)
    return splits, hashlib.sha256(manifest_bytes).hexdigest()


def stratified_shuffle(minimal_counts, seed):
    strata = defaultdict(list)
    for index, count in enumerate(minimal_counts):
        strata[count].append(index)
    rng = torch.Generator().manual_seed(seed)
    donors = {}
    for indices in strata.values():
        if len(indices) > 1:
            order = [indices[i] for i in torch.randperm(len(indices), generator=rng).tolist()]
            donors.update(zip(order, order[1:] + order[:1]))
    return donors


@torch.inference_mode()
def evaluate(model, graphs, density, options):
    singles = [Batch.from_data_list([graph]) for graph in graphs]
    z = torch.cat([
        model.encode(batch.x, batch.edge_index, batch=batch.batch, latent_mode="deterministic")[0]
        for batch in singles
    ])
    minimal_counts = [
        graph.num_nodes - graph.link_edge_index[1].unique().numel() for graph in graphs
    ]
    donors = stratified_shuffle(minimal_counts, options["shuffle_seed"])
    all_test = {name: _ReconstructionSummary() for name in ("matched", "density")}
    paired = {name: _ReconstructionSummary() for name in ("matched", "shuffled", "density")}
    rollout_seeds = torch.randint(
        0, 2**31, (len(graphs),),
        generator=torch.Generator().manual_seed(options["rollout_seed"]),
    ).tolist()
    rows = []
    for i, batch in enumerate(singles):
        target, = batch_to_link_targets(batch)
        cover = _matrix(target)
        reach, _ = _closure_and_covers(cover)
        matched, = model.decoder.score(z[i:i + 1], [target])
        donor = donors.get(i)
        row = {
            "target": graphs[i].sample_id, "minimal_atoms": minimal_counts[i],
            "matched_nll": -matched.log_prob.item(), "eligible_decisions": matched.decision_count,
        }
        latents = {"matched": z[i:i + 1]}
        if donor is not None:
            latent = z[donor:donor + 1]
            shuffled, = model.decoder.score(latent, [target])
            assert matched.decision_count == shuffled.decision_count
            latents["shuffled"] = latent
            row.update(
                latent_source=graphs[donor].sample_id,
                shuffled_nll=-shuffled.log_prob.item(),
            )
        row["mean_rollout_cover_f1"] = {}
        for name in (*latents, "density"):
            # Give each arm the same starting RNG state on this target graph.
            rng = torch.Generator().manual_seed(rollout_seeds[i])
            scores = []
            for _ in range(options["rollouts_per_graph"]):
                if name == "density":
                    prediction = density.sample(batch.num_nodes, rng)
                else:
                    prediction = _matrix(model.decoder(
                        latents[name], atom_count=batch.num_nodes, generator=rng,
                    )[0][0])
                comparison = _compare_reconstruction(prediction, cover, reach, 0)
                if name in all_test:
                    all_test[name].add(*comparison)
                if donor is not None:
                    paired[name].add(*comparison)
                scores.append(_prf(*comparison[2])["f1"])
            row["mean_rollout_cover_f1"][name] = float(np.mean(scores))
        rows.append(row)

    paired_rows = [rows[i] for i in sorted(donors)]
    nll_delta = np.array([r["shuffled_nll"] - r["matched_nll"] for r in paired_rows])
    f1_delta = np.array([
        r["mean_rollout_cover_f1"]["matched"] - r["mean_rollout_cover_f1"]["shuffled"]
        for r in paired_rows
    ])
    return {
        "test_graph_count": len(graphs),
        "test_minimal_atom_histogram": dict(Counter(minimal_counts)),
        "density_acceptance_probability_by_size": density.probabilities,
        "distinct_latents_at_1e-5": len(torch.unique((z * 1e5).round(), dim=0)),
        "all_test_mean_graph_nll": float(np.mean([r["matched_nll"] for r in rows])),
        "all_test_free_reconstruction": {name: summary.report() for name, summary in all_test.items()},
        "same_minimal_count_comparison": {
            "graph_count": len(donors),
            "excluded_targets": [rows[i]["target"] for i in range(len(rows)) if i not in donors],
            "free_reconstruction": {name: summary.report() for name, summary in paired.items()},
            "matched_mean_graph_nll": float(np.mean([r["matched_nll"] for r in paired_rows])),
            "shuffled_mean_graph_nll": float(np.mean([r["shuffled_nll"] for r in paired_rows])),
            "shuffled_minus_matched_mean_graph_nll": float(nll_delta.mean()),
            "paired_nll_delta_standard_error": float(nll_delta.std(ddof=1) / np.sqrt(len(donors))),
            "matched_minus_shuffled_mean_cover_f1": float(f1_delta.mean()),
            "paired_cover_f1_delta_standard_error": float(f1_delta.std(ddof=1) / np.sqrt(len(donors))),
        },
        "per_graph": rows,
    }


def main():
    start = perf_counter()
    config = yaml.load((WORK / "config.yaml").read_text(), Loader=get_loader())
    options = config.pop("comparison")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=options["variants"])
    parser.add_argument("seed", type=int, choices=options["training_seeds"])
    args = parser.parse_args()
    variant = options["variants"][args.variant]
    run_dir = WORK / "runs" / args.variant / str(args.seed)
    run_dir.mkdir(parents=True, exist_ok=False)

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    config["training"].update(path=str(run_dir), seed=args.seed)
    config["data"].update(
        split_manifest=str(PILOT / "split.json"), node_features=variant["node_features"],
    )
    config["model"]["encoder"]["in_dim"] = len(variant["node_features"]) or 1
    decoder = config["model"]["decoder"]
    decoder["parent_step_context"] = variant["head"] == "step-mlp"
    if decoder["parent_step_context"]:
        decoder.update(
            parent_logit_mlp_type=LinearSequential,
            parent_logit_mlp_args=[[[33, 16], [16, 1]], [torch.nn.Tanh, torch.nn.Identity]],
        )

    (train, val, test), split_hash = prepare_dataset(config["data"])
    validator = DefaultValidator("cpu", evaluate_graph_nll, apply_autoencoder_score)
    trainer = Trainer(config, train_graph_nll, apply_model=apply_autoencoder_score, validator=validator)
    train_loader, val_loader, _ = trainer.prepare_dataloaders(
        train_dataset=train, val_dataset=val, test_dataset=test,
    )
    training_start = perf_counter()
    training, validation = trainer.run_training(train_loader, val_loader)
    testing_start = perf_counter()
    assert trainer.epoch == config["training"]["num_epochs"]
    selection = yaml.safe_load(trainer.selection_path.read_text())
    checkpoint = trainer.data_path / selection["checkpoint"]
    model = CausalSetAutoencoder.load(checkpoint).eval()
    metrics = evaluate(model, test, DensityBaseline.fit(train_loader), options)
    metrics["run"] = {
        "variant": args.variant, "training_seed": args.seed, "device": "cpu",
        "torch_threads": torch.get_num_threads(),
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "pyg": torch_geometric.__version__, "numpy": np.__version__, "zarr": zarr.__version__},
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "split_counts": {"train": len(train), "validation": len(val), "test": len(test)},
        "pilot_split_sha256": split_hash,
        "epochs": trainer.epoch,
        "selected_epoch_one_based": trainer.best_epoch + 1,
        "selected_validation_mean_graph_nll": trainer.best_score,
        "checkpoint": str(checkpoint.relative_to(WORK)),
        "config": str((trainer.data_path / "config.yaml").relative_to(WORK)),
        "training_mean_std_by_epoch": training.tolist(),
        "validation_history": validation,
        "rollout_seed": options["rollout_seed"],
        "rollouts_per_graph": options["rollouts_per_graph"],
        "shuffle_seed": options["shuffle_seed"],
        "wall_seconds": {"setup": training_start - start,
                         "training_and_validation": testing_start - training_start,
                         "test": perf_counter() - testing_start,
                         "total": perf_counter() - start},
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main()
