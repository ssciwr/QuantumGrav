"""Fit and evaluate paired decoder-only memorization arms on the pilot train split."""

import argparse
import copy
import csv
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

import torch
import yaml
from torch_geometric.data import Batch

from QuantumGrav.config_utils import get_loader
from QuantumGrav.models import LinearSequential
from QuantumGrav.models.autoregressive_decoder import AutoregressiveDecoder
from QuantumGrav.reconstruction_data import batch_to_link_targets
from QuantumGrav.reconstruction_evaluation import _prf

WORK = Path(__file__).resolve().parent
ABLATION = WORK.parent / "minkowski64-link-ablation"
sys.path.insert(0, str(ABLATION))
from run import prepare_dataset, stratified_shuffle

GRAPH_COUNT = 8
ATOM_COUNT = 64
WIDTH = 16
SELECTION_SEED = 137
SHUFFLE_SEED = 139
ROLLOUT_SEED = 17
ROLLOUTS = 32
UPDATES = 1000
LR = 0.003
CONDITIONS = ("matched", "shuffled", "shared")


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def select_graphs(config):
    (train, _, _), split_hash = prepare_dataset(config)
    strata = defaultdict(list)
    for graph in train:
        count = graph.num_nodes - graph.link_edge_index[1].unique().numel()
        strata[count].append(graph)

    # Choose the largest training stratum, breaking ties by minimal-atom count.
    count = min(strata, key=lambda count: (-len(strata[count]), count))
    candidates = strata[count]
    order = torch.randperm(
        len(candidates), generator=torch.Generator().manual_seed(SELECTION_SEED)
    ).tolist()
    targets, rows, seen = [], [], set()
    for index in order:
        graph = candidates[index]
        target, = batch_to_link_targets(Batch.from_data_list([graph]))
        digest = hashlib.sha256(target.to(torch.uint8).numpy().tobytes()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        targets.append(target)
        rows.append({
            "sample_id": graph.sample_id,
            "minimal_atoms": count,
            "cover_links": int(target.sum()),
            "ordered_cover_sha256": digest,
        })
        if len(targets) == GRAPH_COUNT:
            break
    if len(targets) != GRAPH_COUNT:
        raise ValueError("The chosen training stratum has too few distinct covers.")

    donors = stratified_shuffle([count] * GRAPH_COUNT, SHUFFLE_SEED)
    seeds = torch.randint(
        0, 2**31, (GRAPH_COUNT,),
        generator=torch.Generator().manual_seed(ROLLOUT_SEED),
    ).tolist()
    for i, row in enumerate(rows):
        row.update(shuffled_index=donors[i], shuffled_sample_id=rows[donors[i]]["sample_id"],
                   rollout_seed=seeds[i])
    return targets, {
        "split": "train", "pilot_split_sha256": split_hash, "atom_count": ATOM_COUNT,
        "training_stratum_size": len(candidates), "selection_seed": SELECTION_SEED,
        "shuffle_seed": SHUFFLE_SEED, "rollout_seed": ROLLOUT_SEED, "graphs": rows,
    }


def fit(decoder, initial_latents, targets, output):
    decoder.train()
    latents = torch.nn.Parameter(initial_latents.clone())
    optimizer = torch.optim.Adam([*decoder.parameters(), latents], lr=LR)
    with (output / "learning_curve.csv").open("w") as file:
        curve = csv.writer(file)
        curve.writerow(["completed_updates", "mean_teacher_forced_link_nll"])
        for update in range(UPDATES + 1):
            optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(update < UPDATES):
                scores = decoder.score(latents.expand(GRAPH_COUNT, -1), targets)
                loss = -torch.stack([score.log_prob for score in scores]).mean()
            value = loss.item()
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite loss after {update} updates.")
            curve.writerow([update, value])
            if update % 100 == 0:
                file.flush()
                print(f"{output.parent.name}/{output.name} {update}: {value:.3f}", flush=True)
            if update < UPDATES:
                loss.backward()
                optimizer.step()

    decoder.eval()
    torch.save(decoder.state_dict(), output / "decoder.pt")
    torch.save(latents.detach(), output / "latents.pt")
    return latents.detach()


@torch.inference_mode()
def evaluate(individual, shared, latents, shared_latent, targets, graphs):
    rows = []
    for i, (target, graph) in enumerate(zip(targets, graphs)):
        row = dict(graph)
        cover = target.bool()
        conditions = {
            "matched": (individual, latents[i]),
            "shuffled": (individual, latents[graph["shuffled_index"]]),
            "shared": (shared, shared_latent[0]),
        }
        for name, (decoder, latent) in conditions.items():
            score = decoder.score(latent, target)
            if "eligible_decisions" in row:
                assert row["eligible_decisions"] == score.decision_count
            row["eligible_decisions"] = score.decision_count
            rng = torch.Generator().manual_seed(graph["rollout_seed"])
            f1s = []
            for _ in range(ROLLOUTS):
                links, _, _ = decoder(latent, atom_count=ATOM_COUNT, generator=rng)
                prediction = links.to_dense().bool()
                f1s.append(_prf(int((prediction & cover).sum()),
                                int(prediction.sum()), graph["cover_links"])["f1"])
            row[name] = {
                "teacher_forced_link_nll": -score.log_prob.item(),
                "mean_free_cover_f1": mean(f1s), "rollout_cover_f1": f1s,
                "exact_cover_matches": f1s.count(1.0),
            }
        rows.append(row)
    summary = {
        name: {
            "mean_teacher_forced_link_nll": mean(row[name]["teacher_forced_link_nll"] for row in rows),
            "mean_free_cover_f1": mean(row[name]["mean_free_cover_f1"] for row in rows),
            "exact_cover_matches": sum(row[name]["exact_cover_matches"] for row in rows),
        }
        for name in CONDITIONS
    }
    return {"means": summary, "per_graph": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=(7, 17))
    parser.add_argument("--output", type=Path, default=WORK / "runs")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)

    config = yaml.load((ABLATION / "config.yaml").read_text(), Loader=get_loader())
    targets, selection = select_graphs(config["data"])
    decoder_config = config["model"]["decoder"]
    decoder_config.update(
        parent_step_context=True,
        parent_logit_mlp_type=LinearSequential,
        parent_logit_mlp_args=[[[33, 16], [16, 1]], [torch.nn.Tanh, torch.nn.Identity]],
    )
    individual = AutoregressiveDecoder.from_config(decoder_config)
    shared = copy.deepcopy(individual)
    initial = torch.randn(GRAPH_COUNT, WIDTH) * 0.1

    output = args.output / str(args.seed)
    output.mkdir(parents=True, exist_ok=False)
    for arm in ("individual", "shared"):
        (output / arm).mkdir()
    write_json(output / "graph_ids.json", selection)
    # Start the shared latent from the same draw as the first graph's latent.
    latents = fit(individual, initial, targets, output / "individual")
    shared_latent = fit(shared, initial[:1], targets, output / "shared")
    metrics = evaluate(individual, shared, latents, shared_latent, targets, selection["graphs"])
    metrics["run"] = {
        "seed": args.seed, "updates_per_arm": UPDATES, "batch_size": GRAPH_COUNT,
        "optimizer": "Adam", "learning_rate": LR, "rollouts_per_graph": ROLLOUTS,
        "latent_initialization_std": 0.1, "shared_latent_initialization": "first individual draw",
        "device": "cpu", "torch_threads": torch.get_num_threads(),
        "torch_version": torch.__version__,
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=WORK, text=True
        ).strip(),
    }
    write_json(output / "metrics.json", metrics)


if __name__ == "__main__":
    main()
