"""Replay the eight-graph decoder memorization test with or without birth position."""

import argparse
import copy
import importlib.util
import json
import subprocess
from pathlib import Path

import torch
import yaml

from QuantumGrav.config_utils import dump_run_config, get_loader
from QuantumGrav.models import LinearSequential
from QuantumGrav.models.autoregressive_decoder import AutoregressiveDecoder

WORK = Path(__file__).resolve().parent
ORIGINAL = WORK.parent / "minkowski64-decoder-memorization"
spec = importlib.util.spec_from_file_location("original_memorization", ORIGINAL / "run.py")
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)


def initialize(decoder_config, targets, selection):
    baseline = AutoregressiveDecoder.from_config(decoder_config)
    initial = torch.randn(original.GRAPH_COUNT, original.WIDTH) * 0.1

    position_config = copy.deepcopy(decoder_config)
    position_config["parent_birth_position"] = True
    position_config["parent_logit_mlp_args"][0][0][0] += 1
    position_decoder = AutoregressiveDecoder.from_config(position_config)
    state = baseline.state_dict()
    weight_key = "parent_logit_mlp.layers.0.weight"
    state[weight_key] = torch.nn.functional.pad(state[weight_key], (0, 1))
    position_decoder.load_state_dict(state)

    # Check every candidate logit on the original prefixes for both latent initializations.
    with torch.inference_mode():
        baseline.eval()
        position_decoder.eval()
        max_difference = 0.0
        for latents in (initial, initial[:1].expand_as(initial)):
            logits = []
            with baseline.parent_logit_mlp.register_forward_hook(
                lambda _module, _args, output: logits.append(output)
            ):
                baseline.score(latents, targets)
            position_logits = []
            with position_decoder.parent_logit_mlp.register_forward_hook(
                lambda _module, _args, output: position_logits.append(output)
            ):
                position_decoder.score(latents, targets)
            torch.testing.assert_close(torch.cat(position_logits), torch.cat(logits))
            max_difference = max(
                max_difference, (torch.cat(position_logits) - torch.cat(logits)).abs().max().item()
            )
        # Check paired initial free samples with the original per-graph generators.
        for latent, graph in zip(initial, selection["graphs"]):
            seed = graph["rollout_seed"]
            sampled_covers = [
                decoder(latent, atom_count=original.ATOM_COUNT,
                        generator=torch.Generator().manual_seed(seed))[0].to_dense()
                for decoder in (baseline, position_decoder)
            ]
            torch.testing.assert_close(*sampled_covers, atol=0, rtol=0)
    return baseline, position_decoder, position_config, initial, max_difference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=(7, 17))
    parser.add_argument("position", choices=("disabled", "enabled"))
    parser.add_argument("--output", type=Path, default=WORK / "runs")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)

    config = yaml.load((original.ABLATION / "config.yaml").read_text(), Loader=get_loader())
    targets, selection = original.select_graphs(config["data"])
    old_run = ORIGINAL / "runs" / str(args.seed)
    if selection != json.loads((old_run / "graph_ids.json").read_text()):
        raise ValueError("Selected covers, ordering, shuffle or rollout seeds differ from the original run.")

    decoder_config = config["model"]["decoder"]
    decoder_config.update(
        parent_step_context=True,
        parent_logit_mlp_type=LinearSequential,
        parent_logit_mlp_args=[[[33, 16], [16, 1]], [torch.nn.Tanh, torch.nn.Identity]],
    )
    baseline, position_decoder, position_config, initial, max_difference = initialize(
        decoder_config, targets, selection
    )
    if args.position == "enabled":
        individual, decoder_config = position_decoder, position_config
    else:
        individual, decoder_config = baseline, dict(decoder_config, parent_birth_position=False)
    shared = copy.deepcopy(individual)

    output = args.output / str(args.seed) / args.position
    output.mkdir(parents=True, exist_ok=False)
    for arm in ("individual", "shared"):
        (output / arm).mkdir()
    original.write_json(output / "graph_ids.json", selection)
    settings = json.loads((old_run / "metrics.json").read_text())["run"]
    settings.update(
        parent_birth_position=decoder_config["parent_birth_position"],
        torch_version=str(torch.__version__),
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=WORK, text=True).strip(),
        initial_max_candidate_logit_difference=max_difference,
    )
    (output / "config.yaml").write_text(dump_run_config({"decoder": decoder_config, "run": settings}))
    latents = original.fit(individual, initial, targets, output / "individual")
    shared_latent = original.fit(shared, initial[:1], targets, output / "shared")
    metrics = original.evaluate(
        individual, shared, latents, shared_latent, targets, selection["graphs"]
    )
    metrics["run"] = settings
    original.write_json(output / "metrics.json", metrics)


if __name__ == "__main__":
    main()
