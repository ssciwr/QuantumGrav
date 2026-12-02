"""Audit B0000's payload reads, selection rules, metrics, and artifact digests."""

import argparse
import csv
import json
import os
import struct
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import torch

from run import BASE_SHA, FOLDS, REFERENCES, bootstrap, digest, read_pilot, valid_cover

HERE = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(path.read_text())


def verify_reader(pilot):
    manifest = read_json(pilot / "split.json")
    allowed = {
        manifest["samples"][sid]["sample_index"]
        for fold in FOLDS for sid in manifest["splits"][fold]
    }
    reads = []
    pread = os.pread

    def trace(fd, count, offset):
        result = pread(fd, count, offset)
        reads.append((count, offset, result if count <= 12 else b""))
        return result

    with patch("run.os.pread", trace):
        covers, cohort = read_pilot(pilot)
    assert [len(covers[fold]) for fold in FOLDS] == list(FOLDS.values())

    operations = iter(reads)
    assert next(operations)[:2] == (12, 0)
    offset = 12
    for index in range(512):
        size, start, data = next(operations)
        assert (size, start) == (4, offset)
        edge_count, = struct.unpack("<i", data)
        offset += 4
        if index in allowed:
            assert next(operations)[:2] == (edge_count * 8, offset)
        offset += edge_count * 8
    assert next(operations, None) is None
    return cohort


def verify_results(output, cohort):
    summary = read_json(output / "summary.json")
    manifest = read_json(output / "manifest.json")
    assert manifest["runner_sha256"] == digest(HERE / "run.py")
    assert read_json(output / "cohort.json") == cohort
    ids = [row["sample_id"] for row in cohort["validation"]]
    nonlinear_diffs, shuffle_diffs = [], []
    for seed, references in REFERENCES.items():
        seed_dir = output / str(seed)
        seed_summary = summary[str(seed)]
        rows = read_json(seed_dir / "per_graph.json")
        assert [row["sample_id"] for row in rows] == ids
        assert {row["shuffled"]["donor_id"] for row in rows} == set(ids)
        assert all(row["sample_id"] != row["shuffled"]["donor_id"] for row in rows)
        epoch_zero_nll = []
        for arm, (epoch_ref, threshold_ref, f1_ref) in references.items():
            arm_summary = seed_summary[arm]
            arm_dir = seed_dir / arm
            with (arm_dir / "learning_curve.csv").open() as file:
                curve = list(csv.DictReader(file))
            assert [int(row["epoch"]) for row in curve] == list(range(121))
            epoch_zero_nll.append(float(curve[0]["mean_validation_nll"]))
            selected = min(curve, key=lambda row: float(row["mean_validation_nll"]))
            assert int(selected["epoch"]) == arm_summary["epoch"] == epoch_ref
            assert float(selected["mean_validation_nll"]) == arm_summary["validation_nll"]
            sweep = read_json(arm_dir / "validation_sweep.json")["free_greedy"]
            assert [row["threshold"] for row in sweep] == [n / 100 for n in range(1, 100)]
            best = max(sweep, key=lambda row: row["f1"])
            assert best["threshold"] == arm_summary["threshold"] == threshold_ref
            assert abs(best["f1"] - f1_ref) <= 1e-6
            assert best["f1"] == arm_summary["f1"]
            assert digest(output / arm_summary["checkpoint"]) == arm_summary["checkpoint_sha256"]
            assert arm_summary["targets_changed_prediction_identical"]
            assert arm_summary["reference_nll_verified"]
            assert arm_summary["mean_original_link_nll"] == mean(row[arm]["link_nll"] for row in rows)
        assert epoch_zero_nll[0] == epoch_zero_nll[1]
        assert seed_summary["shuffled"]["threshold"] == seed_summary["mlp_residual"]["threshold"]
        for arm in (*references, "shuffled"):
            arm_summary = seed_summary[arm]
            scored = [row[arm] for row in rows]
            for metric in ("f1", "precision", "recall"):
                assert arm_summary[metric] == mean(row[metric] for row in scored)
            assert arm_summary["exact_ordered_matches"] == sum(row["exact"] for row in scored)
            assert arm_summary["valid_ordered_covers"] == len(ids)
            assert all(row["valid_ordered_cover"] for row in scored)
        nonlinear_diffs.append([row["mlp_residual"]["f1"] - row["dot_product"]["f1"] for row in rows])
        shuffle_diffs.append([row["mlp_residual"]["f1"] - row["shuffled"]["f1"] for row in rows])
    assert summary["nonlinear_minus_dot_product"] == bootstrap(nonlinear_diffs)
    assert summary["nonlinear_matched_minus_shuffled"] == bootstrap(shuffle_diffs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--artifacts-only", action="store_true",
                        help="Verify saved artifacts without reopening the pilot.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    examples = torch.zeros((4, 64, 64), dtype=torch.bool)
    examples[0, 0, 1] = examples[0, 1, 2] = True
    examples[1] = examples[0]
    examples[1, 0, 2] = True
    examples[2, 1, 0] = True
    examples[3, 0, 0] = True
    assert valid_cover(examples).tolist() == [True, False, False, False]

    if args.artifacts_only:
        cohort = read_json(args.results / "cohort.json")
    else:
        cohort = verify_reader(HERE.parents[1] / "minkowski64-pilot")
        print("Verified the 448 allowed payload reads.")
    verify_results(args.results, cohort)
    print(f"Verified all {2 * len(BASE_SHA)} result selections and checkpoint digests.")


if __name__ == "__main__":
    main()
