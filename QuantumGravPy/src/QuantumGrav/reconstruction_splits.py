"""Deterministic, source-grouped splits for reconstruction datasets."""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from hashlib import sha256
from math import isclose
from pathlib import Path
from random import Random

import networkx as nx
import torch
from torch.utils.data import Subset

from .reconstruction_data import RECONSTRUCTION_ORDERING, ReconstructionDataset

SPLIT_SCHEMA = "qg-reconstruction-split-v1"
_SPLITS = ("train", "validation", "test")
_GROUP_FIELDS = ("source_group", "parent_id", "repeat_group")
_SOURCE_FIELDS = ("generator_family", "run_id", "rng_seed", "rng_stream", *_GROUP_FIELDS)


def _sample_records(dataset: ReconstructionDataset, iso_max_size: int = 0) -> tuple[dict, dict, dict]:
    records = {}
    indices = {}
    small_graphs = {}
    for index in range(len(dataset)):
        sample = dataset[index]
        sample_id = sample.sample_id
        if sample_id in records:
            raise ValueError(f"Duplicate reconstruction sample ID: {sample_id!r}.")
        file, stored_index = dataset.map_index(index)
        cover_hash = sha256(f"{sample.num_nodes}:".encode())
        # Canonicalize the serialization, independent of edge list order or dtype.
        edges = sorted(sample.link_edge_index.t().tolist())
        for source, dest in edges:
            cover_hash.update(f"{source},{dest};".encode())
        encoder_hash = sha256()
        for tensor in (sample.x, sample.edge_index):
            encoder_hash.update(f"{tensor.dtype}:{tuple(tensor.shape)}:".encode())
            if tensor.numel():
                encoder_hash.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
        records[sample_id] = {
            "atom_count": sample.num_nodes,
            "store": str(Path(file).resolve()),
            "sample_index": int(stored_index),
            "ordered_cover_sha256": cover_hash.hexdigest(),
            "encoder_input_sha256": encoder_hash.hexdigest(),
        }
        if dataset.supervised_features:
            feature_hash = sha256(repr(tuple(dataset.supervised_features.items())).encode())
            for tensor in (sample.feature_target, sample.feature_mask):
                feature_hash.update(f"{tensor.dtype}:{tuple(tensor.shape)}:".encode())
                feature_hash.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
            records[sample_id]["node_supervision_sha256"] = feature_hash.hexdigest()
        indices[sample_id] = index
        fingerprint = records[sample_id]["ordered_cover_sha256"]
        if sample.num_nodes <= iso_max_size and fingerprint not in small_graphs:
            graph = nx.DiGraph()
            graph.add_nodes_from(range(sample.num_nodes))
            graph.add_edges_from(edges)
            small_graphs[fingerprint] = graph
    return records, indices, small_graphs


def _source_groups(sources: Mapping[str, dict]) -> list[list[str]]:
    parent = {sample_id: sample_id for sample_id in sources}

    def root(sample_id):
        while parent[sample_id] != sample_id:
            parent[sample_id] = parent[parent[sample_id]]
            sample_id = parent[sample_id]
        return sample_id

    owner = {}
    for sample_id, source in sources.items():
        keys = [(field, source[field]) for field in _GROUP_FIELDS if field in source]
        family = source.get("generator_family")
        if "run_id" in source:
            keys.append(("run", family, source["run_id"]))
        seed, stream = source.get("rng_seed"), source.get("rng_stream")
        if family is not None and (seed is not None or stream is not None):
            keys.append(("rng", family, seed, stream))
        for key in keys:
            parent[root(sample_id)] = root(owner.setdefault(key, sample_id))

    grouped = defaultdict(list)
    for sample_id in sorted(sources):
        grouped[root(sample_id)].append(sample_id)
    return list(grouped.values())


def _validate_sources(sources: Mapping[str, dict]) -> None:
    for sample_id, source in sources.items():
        if not isinstance(source, Mapping) or set(source).difference(_SOURCE_FIELDS):
            raise ValueError(f"Invalid source fields for {sample_id!r}.")
        for field, value in source.items():
            if field == "rng_seed" and type(value) is int:
                continue
            if not isinstance(value, str) or not value:
                raise ValueError(f"Invalid {field!r} for {sample_id!r}.")


def _cross_fold_isomorphisms(small_graphs, by_cover, fold):
    # Compare one representative per ordered hash within each degree-signature bucket.
    buckets = defaultdict(list)
    for fingerprint, graph in sorted(small_graphs.items()):
        degrees = tuple(sorted((graph.in_degree(node), graph.out_degree(node)) for node in graph))
        for equivalent in buckets[degrees]:
            if nx.is_isomorphic(small_graphs[equivalent[0]], graph):
                equivalent.append(fingerprint)
                break
        else:
            buckets[degrees].append([fingerprint])

    result = []
    for classes in buckets.values():
        for equivalent in classes:
            if len(equivalent) == 1:
                continue
            ids = sorted(sample_id for digest in equivalent for sample_id in by_cover[digest])
            folds = sorted({fold[i] for i in ids})
            if len(folds) > 1:
                result.append({"sample_ids": ids, "folds": folds, "ordered_cover_hashes": equivalent})
    return result


def _audit(records: dict, groups: list[list[str]], splits: dict, small_graphs: dict) -> dict:
    by_cover = defaultdict(list)
    by_store = defaultdict(list)
    fold = {sample_id: name for name, ids in splits.items() for sample_id in ids}
    group_ids = {sample_id: group[0] for group in groups for sample_id in group}
    for sample_id, record in records.items():
        fingerprint = record["ordered_cover_sha256"]
        by_cover[fingerprint].append(sample_id)
        by_store[record["store"]].append((record["sample_index"], fingerprint))
    coverage = {}
    for name, ids in splits.items():
        families = Counter(records[i]["source"].get("generator_family") for i in ids)
        coverage[name] = {
            "sample_count": len(ids),
            "by_atom_count": dict(Counter(str(records[i]["atom_count"]) for i in ids)),
            "by_generator_family": {family: count for family, count in families.items() if family is not None},
            "unknown_generator_family_count": families[None],
        }
    sequences = defaultdict(list)
    for store, entries in by_store.items():
        # A whole repeated sequence is stronger evidence than a single common poset.
        if len(entries) > 1:
            sequences[tuple(digest for _, digest in sorted(entries))].append(store)
    return {
        "coverage": coverage,
        "exact_ordered_cover_repeats": {
            fingerprint: {
                "sample_ids": ids,
                "folds": sorted({fold[i] for i in ids}),
                "declared_groups": sorted({group_ids[i] for i in ids}),
            }
            for fingerprint, ids in by_cover.items()
            if len(ids) > 1
        },
        "cross_fold_isomorphisms": _cross_fold_isomorphisms(small_graphs, by_cover, fold),
        "repeated_store_sequences": [stores for stores in sequences.values() if len(stores) > 1],
    }


def create_reconstruction_split(
    dataset: ReconstructionDataset,
    *,
    seed: int,
    ratios: Sequence[float] = (0.8, 0.1, 0.1),
    source_by_id: Mapping[str, dict] | None = None,
    iso_max_size: int = 0,
) -> dict:
    """Build a JSON-compatible manifest with split membership and provenance."""
    if type(seed) is not int:
        raise ValueError("The reconstruction split seed must be an integer.")
    if len(ratios) != 3 or not all(0 <= ratio <= 1 for ratio in ratios) or not isclose(sum(ratios), 1):
        raise ValueError("Provide three nonnegative reconstruction split ratios summing to one.")
    if ratios[0] == 0:
        raise ValueError("The reconstruction training ratio must be positive.")

    if type(iso_max_size) is not int or iso_max_size < 0:
        raise ValueError("The isomorphism size limit must be a nonnegative integer.")
    records, _, small_graphs = _sample_records(dataset, iso_max_size)
    records = dict(sorted(records.items()))
    if source_by_id is None:
        source_by_id = {}
    if set(source_by_id).difference(records):
        raise ValueError("Source metadata contains unknown reconstruction sample IDs.")
    _validate_sources(source_by_id)
    sources = {i: dict(source_by_id.get(i, {})) for i in records}
    for sample_id, record in records.items():
        record["source"] = sources[sample_id]

    groups = _source_groups(sources)
    targets = {name: ratio * len(records) for name, ratio in zip(_SPLITS, ratios) if ratio}
    if len(groups) < len(targets):
        raise ValueError("Fewer source groups than requested nonempty reconstruction splits.")
    allocation = groups.copy()
    Random(seed).shuffle(allocation)
    allocation.sort(key=len, reverse=True)

    splits = {name: [] for name in _SPLITS}
    for index, group in enumerate(allocation):
        empty = [name for name in targets if not splits[name]]
        candidates = empty if len(empty) == len(allocation) - index else targets
        # The largest remaining deficit minimizes the increase in squared count error.
        name = max(candidates, key=lambda name: targets[name] - len(splits[name]))
        splits[name].extend(group)
    for sample_ids in splits.values():
        sample_ids.sort()

    return {
        "schema": SPLIT_SCHEMA,
        "ordering": RECONSTRUCTION_ORDERING,
        "seed": seed,
        "ratios": {name: float(ratio) for name, ratio in zip(_SPLITS, ratios)},
        "samples": records,
        "splits": splits,
        "isomorphism_max_size": iso_max_size,
        **_audit(records, groups, splits, small_graphs),
    }


def replay_reconstruction_split(
    dataset: ReconstructionDataset, manifest: Mapping
) -> tuple[Subset, Subset, Subset]:
    """Resolve saved IDs to current dataset indices, in train/validation/test order."""
    if (
        manifest.get("schema") != SPLIT_SCHEMA
        or manifest.get("ordering") != RECONSTRUCTION_ORDERING
    ):
        raise ValueError("Unsupported reconstruction split schema or ordering.")
    records, indices, _ = _sample_records(dataset)
    saved, splits = manifest["samples"], manifest["splits"]
    if set(records) != set(saved) or set(splits) != set(_SPLITS):
        raise ValueError("Reconstruction split manifest does not match the dataset IDs or folds.")
    for sample_id, record in records.items():
        for key in (
            "atom_count", "ordered_cover_sha256", "encoder_input_sha256", "node_supervision_sha256",
        ):
            if record.get(key) != saved[sample_id].get(key):
                raise ValueError(f"Reconstruction split content changed for {sample_id!r} ({key}).")
    fold = {}
    subsets = []
    for name in _SPLITS:
        subset = []
        for sample_id in splits[name]:
            if sample_id in fold or sample_id not in indices:
                raise ValueError(f"Invalid reconstruction split membership for {sample_id!r}.")
            fold[sample_id] = name
            subset.append(indices[sample_id])
        subsets.append(Subset(dataset, subset))
    if set(fold) != set(indices) or not splits["train"]:
        raise ValueError("Reconstruction splits must assign each sample once and include training data.")
    sources = {i: item["source"] for i, item in saved.items()}
    _validate_sources(sources)
    for group in _source_groups(sources):
        if len({fold[sample_id] for sample_id in group}) != 1:
            raise ValueError(f"Declared source group crosses reconstruction splits: {group[0]!r}.")
    return subsets[0], subsets[1], subsets[2]
