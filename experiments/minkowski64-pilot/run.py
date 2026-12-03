"""Train and evaluate the documented deterministic autoencoder on fresh sprinklings."""
import json
import logging
import platform
import subprocess
from collections import Counter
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
from QuantumGrav.models import CausalSetAutoencoder
from QuantumGrav.models.causal_set_autoencoder import (
    apply_autoencoder_score,
    evaluate_graph_nll,
    train_graph_nll,
)
from QuantumGrav.reconstruction_data import (
    MATRIX_ORIENTATION,
    RECONSTRUCTION_SCHEMA,
    ReconstructionDataset,
    _closure_and_covers,
    batch_to_link_targets,
)
from QuantumGrav.reconstruction_evaluation import (
    DensityBaseline,
    ReconstructionEvaluator,
    _compare_reconstruction,
    _matrix,
    _ReconstructionSummary,
)
from QuantumGrav.reconstruction_splits import (
    create_reconstruction_split,
    replay_reconstruction_split,
)
from QuantumGrav.train import Trainer

WORK = Path(__file__).resolve().parent
REPO = WORK.parents[1]
SPLIT_SEED, TRAIN_SEED, ROLLOUT_SEED, SHUFFLE_SEED = 109, 7, 17, 137
ROLLOUTS = 3


def write_json(name, data):
    (WORK / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def prepare_dataset():
    packed = np.fromfile(WORK / "links.bin", dtype="<i4")
    count, size, base_seed = map(int, packed[:3])
    assert (count, size, base_seed) == (512, 64, 64000)
    covers = np.zeros((count, size, size), dtype=np.uint8)
    offset = 3
    for cover in covers:
        links = int(packed[offset])
        offset += 1
        source, destination = packed[offset:offset + 2 * links].reshape(links, 2).T
        assert np.all((0 <= source) & (source < destination) & (destination < size))
        cover[source, destination] = 1
        assert cover.sum() == links
        offset += 2 * links
    assert offset == len(packed)
    assert len({cover.tobytes() for cover in covers}) == count
    store = WORK / "sprinklings.zarr"
    group = zarr.open_group(store, mode="w")
    group.attrs.update(schema=RECONSTRUCTION_SCHEMA, matrix_orientation=MATRIX_ORIENTATION)
    group.create_array("atomcount", data=np.full(count, size, dtype=np.int32))
    group.create_array("link_matrix", data=covers, chunks=(1, size, size))
    dataset = ReconstructionDataset([store], WORK / "loader")
    sources = {
        f"{store}#{i}": {
            "generator_family": "1+1D Minkowski causal diamond",
            "rng_seed": base_seed + i + 1,
        }
        for i in range(count)
    }
    manifest = create_reconstruction_split(
        dataset, seed=SPLIT_SEED, ratios=(0.75, 0.125, 0.125), source_by_id=sources,
    )
    write_json("split.json", manifest)
    splits = tuple(list(fold) for fold in replay_reconstruction_split(dataset, manifest))
    assert tuple(map(len, splits)) == (384, 64, 64)
    for graph in (graph for fold in splits for graph in fold):
        index = int(graph.sample_id.rsplit("#", 1)[1])
        np.testing.assert_array_equal(graph.link_edge_index.numpy(), np.array(covers[index].nonzero()))
    write_json("seeds.json", {
        "julia_rng": "Xoshiro",
        "sprinkling_seed_rule": "64000 + one-based generation index",
        "sprinkling_seeds": list(range(base_seed + 1, base_seed + count + 1)),
        "split": SPLIT_SEED, "training": TRAIN_SEED, "rollout": ROLLOUT_SEED,
        "latent_shuffle": SHUFFLE_SEED,
    })
    return splits


@torch.inference_mode()
def shuffle_test(model, graphs):
    singles = [Batch.from_data_list([graph]) for graph in graphs]
    z = torch.cat([
        model.encode(batch.x, batch.edge_index, batch=batch.batch, latent_mode="deterministic")[0]
        for batch in singles
    ])
    sizes = {batch.num_nodes for batch in singles}
    assert sizes == {64}
    generator = torch.Generator().manual_seed(SHUFFLE_SEED)
    order = torch.randperm(len(z), generator=generator)
    permutation = torch.empty_like(order)
    permutation[order] = order.roll(1)
    assert torch.all(permutation != torch.arange(len(z)))
    rollout_rng = torch.Generator().manual_seed(ROLLOUT_SEED)
    summary = _ReconstructionSummary()
    matched_nll, shuffled_nll = [], []
    decision_count = 0
    for i, batch in enumerate(singles):
        target, = batch_to_link_targets(batch)
        latent = z[permutation[i]:permutation[i] + 1]
        matched, = model.decoder.score(z[i:i + 1], [target])
        shuffled, = model.decoder.score(latent, [target])
        assert matched.decision_count == shuffled.decision_count
        decision_count += matched.decision_count
        matched_nll.append(-matched.log_prob.item())
        shuffled_nll.append(-shuffled.log_prob.item())
        cover = _matrix(target)
        reach, _ = _closure_and_covers(cover)
        for _ in range(ROLLOUTS):
            sample = model.decoder(latent, atom_count=batch.num_nodes, generator=rollout_rng)[0][0]
            summary.add(*_compare_reconstruction(_matrix(sample), cover, reach, 0))
    delta = np.subtract(shuffled_nll, matched_nll)
    return {
        "shuffled_mean_graph_nll": float(np.mean(shuffled_nll)),
        "shuffled_nll_per_eligible_decision": sum(shuffled_nll) / decision_count,
        "matched_mean_graph_nll": float(np.mean(matched_nll)),
        "shuffled_minus_matched_mean_graph_nll": float(delta.mean()),
        "matched_lower_nll_graph_count": int((delta > 0).sum()),
        "paired_delta_standard_error": float(delta.std(ddof=1) / np.sqrt(len(delta))),
        "free_reconstruction": summary.report(),
        "per_graph": [
            {
                "target": graphs[i].sample_id, "latent_source": graphs[permutation[i]].sample_id,
                "matched_nll": matched_nll[i], "shuffled_nll": shuffled_nll[i],
            }
            for i in range(len(graphs))
        ],
        "distinct_latents_at_1e-5": len(torch.unique((z * 1e5).round(), dim=0)),
        "test_minimal_element_count_histogram": dict(Counter(
            graph.num_nodes - graph.link_edge_index[1].unique().numel() for graph in graphs
        )),
    }


def main():
    start = perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train, val, test = prepare_dataset()
    config = yaml.load(
        (REPO / "QuantumGravPy/docs/causal_set_autoencoder.yaml").read_text(),
        Loader=get_loader(),
    )
    config["training"].update(
        device="cpu", path=str(WORK / "runs"), seed=TRAIN_SEED, num_epochs=12,
        batch_size=16, shuffle=True,
    )
    config["validation"]["batch_size"] = config["testing"]["batch_size"] = 16
    config["data"] = {
        "schema": RECONSTRUCTION_SCHEMA, "split_manifest": str(WORK / "split.json"),
        "encoder_connectivity": "links", "node_features": [],
    }
    validator = DefaultValidator("cpu", evaluate_graph_nll, apply_autoencoder_score)
    trainer = Trainer(config, train_graph_nll, apply_model=apply_autoencoder_score, validator=validator)
    train_loader, val_loader, test_loader = trainer.prepare_dataloaders(
        train_dataset=train, val_dataset=val, test_dataset=test,
    )
    training_start = perf_counter()
    training, validation = trainer.run_training(train_loader, val_loader)
    testing_start = perf_counter()
    assert trainer.epoch == 12
    selection = yaml.safe_load(trainer.selection_path.read_text())
    checkpoint = trainer.data_path / selection["checkpoint"]
    model = CausalSetAutoencoder.load(checkpoint).eval()
    evaluator = ReconstructionEvaluator("cpu", seed=ROLLOUT_SEED, rollouts_per_graph=ROLLOUTS, iso_max_size=0)
    metrics = evaluator.evaluate(
        model, test_loader, latent_mode="deterministic", density=DensityBaseline.fit(train_loader),
        split="test",
    )
    metrics["same_size_latent_shuffle"] = shuffle_test(model, test)
    assert np.isclose(metrics["observed_prefix"]["mean_graph_nll"],
                      metrics["same_size_latent_shuffle"]["matched_mean_graph_nll"], atol=1e-8)
    metrics["run"] = {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "device": "cpu", "torch_threads": torch.get_num_threads(),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "pyg": torch_geometric.__version__, "numpy": np.__version__, "zarr": zarr.__version__},
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "split_counts": {"train": len(train), "validation": len(val), "test": len(test)},
        "epochs": trainer.epoch, "selected_epoch_one_based": trainer.best_epoch + 1,
        "selected_validation_mean_graph_nll": trainer.best_score,
        "checkpoint": str(checkpoint.relative_to(WORK)),
        "config": str((trainer.data_path / "config.yaml").relative_to(WORK)),
        "training_mean_std_by_epoch": training.tolist(),
        "validation_history": validation,
        "wall_seconds": {"python_setup": training_start - start,
                         "training_and_validation": testing_start - training_start,
                         "test": perf_counter() - testing_start,
                         "python_total": perf_counter() - start},
    }
    write_json("metrics.json", metrics)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main()
