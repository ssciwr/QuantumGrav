import json
from pathlib import Path

import numpy as np
import pytest
import torch
import zarr
from torch_geometric.data import Batch, Data
from torch_geometric.loader import DataLoader

from QuantumGrav import (
    ReconstructionDataset,
    batch_to_link_targets,
    create_reconstruction_split,
    replay_reconstruction_split,
)


def write_store(tmp_path, filename="causal_sets.zarr"):
    """Write the padded sample-first layout with a real Zarr writer."""
    path = tmp_path / filename
    group = zarr.open_group(path, mode="w")
    group.attrs.update(
        schema="qg-reconstruction-padded-v1",
        matrix_orientation="source_row_destination_column",
    )
    counts = np.array([3, 4, 1, 5], dtype=np.int32)
    links = np.zeros((len(counts), 7, 7), dtype=np.float32)
    adjacency = links.copy()
    # Chain in stored node order (future, past, middle) and an ordered diamond.
    links[0, [1, 2], [2, 0]] = 1
    links[1, [0, 0, 1, 2], [1, 2, 3, 3]] = 1
    adjacency[:] = links
    adjacency[0, 1, 0] = 1
    adjacency[1, 0, 3] = 1
    # Positive entries in storage padding must never turn into graph edges.
    links[0, 6, 6] = 9
    group.create_array("atomcount", data=counts)
    group.create_array("link_matrix", data=links, chunks=(1, 7, 7))
    group.create_array("adjacency_matrix", data=adjacency, chunks=(1, 7, 7))
    feature = np.arange(28, dtype=np.float32).reshape(4, 7)
    group.create_array("node_label", data=feature)
    group.create_array("node_vectors", data=np.stack((feature + 100, -feature), axis=-1))
    return path, group


def dense(count, edges):
    expected = torch.zeros((count, count), dtype=torch.bool)
    for source, dest in edges:
        expected[source, dest] = True
    return expected


def test_reconstruction_zarr_to_pyg_batch(tmp_path):
    path, _ = write_store(tmp_path)
    dataset = ReconstructionDataset(
        [path],
        tmp_path,
        node_features=("node_label", "node_vectors"),
        encoder_connectivity="adjacency",
    )
    assert len(dataset) == 4  # Nmax is 7, not 4.
    assert [dataset[i].num_nodes for i in range(len(dataset))] == [3, 4, 1, 5]
    batch = next(iter(DataLoader(dataset, batch_size=4)))
    assert batch.ptr.tolist() == [0, 3, 7, 8, 13]
    assert batch.num_nodes == 13
    assert batch.link_edge_index.tolist() == [[0, 1, 3, 3, 4, 5], [1, 2, 4, 5, 6, 6]]
    assert batch.edge_index.tolist() == [[0, 0, 1, 3, 3, 3, 4, 5], [1, 2, 2, 4, 5, 6, 6, 6]]
    assert batch.node_permutation.tolist() == [1, 2, 0, 0, 1, 2, 3, 0, 0, 1, 2, 3, 4]
    labels = torch.tensor([1, 2, 0, 7, 8, 9, 10, 14, 21, 22, 23, 24, 25], dtype=batch.x.dtype)
    torch.testing.assert_close(batch.x, torch.stack((labels, labels + 100, -labels), dim=1))
    assert batch.sample_id == [f"{path.resolve()}#{i}" for i in range(4)]

    targets = batch_to_link_targets(batch)
    expected = [
        dense(3, [(0, 1), (1, 2)]),
        dense(4, [(0, 1), (0, 2), (1, 3), (2, 3)]),
        dense(1, []),
        dense(5, []),
    ]
    assert len(targets) == len(expected)
    for target, want in zip(targets, expected):
        torch.testing.assert_close(target, want)


def test_reconstruction_indexes_multiple_read_only_stores(tmp_path):
    first, _ = write_store(tmp_path, "first.zarr")
    second, second_group = write_store(tmp_path, "second.zarr")
    second_group["atomcount"][3] = 6
    dataset = ReconstructionDataset([first, second], tmp_path)
    assert len(dataset) == 8
    assert [dataset[i].num_nodes for i in range(len(dataset))] == [3, 4, 1, 5, 3, 4, 1, 6]
    assert dataset[3].sample_id == f"{first.resolve()}#3"
    assert dataset[4].sample_id == f"{second.resolve()}#0"
    assert dataset[-8].sample_id == dataset[0].sample_id == f"{first.resolve()}#0"
    assert dataset[-1].sample_id == dataset[7].sample_id == f"{second.resolve()}#3"
    assert dataset[-1].num_nodes == dataset[7].num_nodes == 6
    for idx in [-9, 8]:
        with pytest.raises(IndexError, match=rf"{idx} is out of range for 8 samples"):
            dataset[idx]

    opened = list(dataset.stores.values())
    assert len(opened) == 2
    for store, group in opened:
        assert group.store is store
        assert group.read_only
    dataset.close()
    assert not dataset.stores


@pytest.mark.parametrize("remove", ["adjacency_matrix", "link_matrix"])
def test_either_matrix_and_featureless_fallback(tmp_path, remove):
    path, group = write_store(tmp_path)
    del group[remove]
    sample = ReconstructionDataset([path], tmp_path, float_type=torch.float64)[0]
    torch.testing.assert_close(sample.x, torch.ones((3, 1), dtype=torch.float64))
    torch.testing.assert_close(sample.edge_index, sample.link_edge_index)
    torch.testing.assert_close(
        batch_to_link_targets(Batch.from_data_list([sample]))[0],
        dense(3, [(0, 1), (1, 2)]),
    )


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("layout", "schema"),
        ("orientation", "matrix_orientation"),
        ("count_field", "atomcount"),
        ("features", "feature 'bad_feature'"),
    ],
)
def test_rejects_bad_schema_at_construction(tmp_path, case, message):
    path, group = write_store(tmp_path)
    if case == "layout":
        del group.attrs["schema"]
    elif case == "orientation":
        group.attrs["matrix_orientation"] = "destination_row_source_column"
    elif case == "count_field":
        del group["atomcount"]
    else:
        group.create_array("bad_feature", data=np.zeros((4, 6)))
    names = ("bad_feature",) if case == "features" else ()
    with pytest.raises(ValueError, match=rf"causal_sets.zarr: .*{message}"):
        ReconstructionDataset([path], tmp_path, node_features=names)


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("count", "atomcount 0"),
        ("cycle", "cycle"),
        ("non_binary", "binary values"),
        ("disagreement", "disagree on reachability"),
        ("shortcut", "redundant edge"),
        ("sparse_adjacency", "transitive closure"),
        ("feature", "finite values"),
    ],
)
def test_rejects_bad_samples_on_read(tmp_path, case, message):
    path, group = write_store(tmp_path)
    if case == "count":
        group["atomcount"][0] = 0
    elif case == "cycle":
        group["link_matrix"][0, 0, 1] = 1
    elif case == "non_binary":
        group["link_matrix"][0, 0, 1] = np.nan
    elif case == "disagreement":
        group["adjacency_matrix"][0, 1, 0] = 0
    elif case == "shortcut":
        group["link_matrix"][0, 1, 0] = 1
    elif case == "sparse_adjacency":
        del group["link_matrix"]
        group["adjacency_matrix"][0, 1, 0] = 0
    else:
        group["node_label"][0, 1] = np.inf
    dataset = ReconstructionDataset([path], tmp_path, node_features=("node_label",))
    with pytest.raises(ValueError, match=rf"causal_sets.zarr#0: .*{message}"):
        dataset[0]


def test_rejects_link_shortcut_without_two_edge_witness(tmp_path):
    path, group = write_store(tmp_path)
    del group["adjacency_matrix"]
    links = np.zeros((4, 4), dtype=np.float32)
    links[[0, 1, 2, 0], [1, 2, 3, 3]] = 1
    group["link_matrix"][1, :4, :4] = links
    dataset = ReconstructionDataset([path], tmp_path)
    with pytest.raises(ValueError, match=r"causal_sets.zarr#1: .*redundant edge"):
        dataset[1]


def test_rejects_cross_graph_links_and_obsolete_processed_samples(tmp_path):
    path, _ = write_store(tmp_path)
    legacy_dir = tmp_path / "processed"
    legacy_dir.mkdir()
    obsolete = Data(x=torch.ones(3, 1))
    torch.save(obsolete, legacy_dir / "data_0.pt")
    dataset = ReconstructionDataset([path], tmp_path)
    batch = next(iter(DataLoader(dataset, batch_size=2)))
    batch.link_edge_index = torch.tensor([[2], [3]])
    with pytest.raises(ValueError, match="cross-graph edge"):
        batch_to_link_targets(batch)
    with pytest.raises(ValueError, match="ReconstructionDataset"):
        batch_to_link_targets(Batch.from_data_list([obsolete]))

    cache_path = Path(dataset.processed_dir)
    assert not cache_path.exists()
    cache_path.mkdir()
    torch.save(obsolete, cache_path / "data_0.pt")
    with pytest.raises(ValueError, match="Use a fresh output directory"):
        ReconstructionDataset([path], tmp_path)


def test_repeated_generator_evidence_and_grouped_replay(tmp_path):
    a, _ = write_store(tmp_path, "run-a.zarr")
    b, _ = write_store(tmp_path, "run-b.zarr")
    c, third = write_store(tmp_path, "other.zarr")
    third["atomcount"][0] = 4
    dataset = ReconstructionDataset([a, b, c], tmp_path)
    def sample_id(path, index):
        return f"{path.resolve()}#{index}"

    sources = {
        sample_id(path, i): {"generator_family": "sprinkling", "run_id": f"run-{run}", "rng_seed": 7}
        for run, path in enumerate((a, b))
        for i in range(4)
    }
    # The repeated stores model two generator calls that restart the same stream.
    # A linked parent extends the group transitively across run and file boundaries.
    sources[sample_id(a, 0)]["parent_id"] = "source-parent"
    sources[sample_id(c, 0)] = {"generator_family": "variant", "parent_id": "source-parent"}
    sources[sample_id(c, 2)] = {"generator_family": "independent"}

    manifest = create_reconstruction_split(
        dataset, seed=5, ratios=(0.5, 0.25, 0.25), source_by_id=sources,
    )
    ids = manifest["splits"]
    assert set(sources).difference({sample_id(c, 2)}) <= set(ids["train"])
    assert manifest["repeated_store_sequences"] == [[str(a), str(b)]]
    singleton = next(
        entry for entry in manifest["exact_ordered_cover_repeats"].values()
        if sample_id(c, 2) in entry["sample_ids"]
    )
    assert "train" in singleton["folds"] and len(singleton["folds"]) == 2
    assert len(singleton["declared_groups"]) == 2
    assert manifest["coverage"]["train"]["by_generator_family"] == {"sprinkling": 8, "variant": 1}
    assert manifest["coverage"]["train"]["by_atom_count"] == {"1": 2, "3": 2, "4": 3, "5": 2}
    assert sum(entry["sample_count"] for entry in manifest["coverage"].values()) == 12

    reordered = ReconstructionDataset([c, b, a], tmp_path)
    replayed = replay_reconstruction_split(reordered, json.loads(json.dumps(manifest)))
    assert [[sample.sample_id for sample in subset] for subset in replayed] == list(ids.values())
    assert create_reconstruction_split(
        reordered, seed=5, ratios=(0.5, 0.25, 0.25), source_by_id=sources,
    ) == manifest

    ids["train"].remove(sample_id(a, 0))
    ids["test"].append(sample_id(a, 0))
    with pytest.raises(ValueError, match="source group crosses"):
        replay_reconstruction_split(dataset, manifest)


def test_declared_repeat_groups_and_changed_graph(tmp_path):
    path, group = write_store(tmp_path)
    dataset = ReconstructionDataset([path], tmp_path)
    first, second = [dataset[i].sample_id for i in range(2)]
    sources = {i: {"repeat_group": "repeated-content"} for i in (first, second)}
    manifest = create_reconstruction_split(dataset, seed=7, source_by_id=sources)
    assert any({first, second} <= set(ids) for ids in manifest["splits"].values())
    group["atomcount"][3] = 6
    with pytest.raises(ValueError, match="split content changed"):
        replay_reconstruction_split(dataset, manifest)
    with pytest.raises(ValueError, match="Fewer source groups"):
        create_reconstruction_split(dataset, seed=7, source_by_id={
            sample.sample_id: {"run_id": "only-run"} for sample in dataset
        })


def test_replay_validates_consumed_encoder_inputs(tmp_path):
    path, group = write_store(tmp_path)
    dataset = ReconstructionDataset(
        [path], tmp_path, node_features=("node_label",), float_type=torch.bfloat16,
    )
    manifest = create_reconstruction_split(dataset, seed=7)
    replay_reconstruction_split(dataset, manifest)

    adjacency_dataset = ReconstructionDataset(
        [path], tmp_path, node_features=("node_label",), float_type=torch.bfloat16,
        encoder_connectivity="adjacency",
    )
    with pytest.raises(ValueError, match="split content changed"):
        replay_reconstruction_split(adjacency_dataset, manifest)

    group["node_label"][0, 0] = 100
    with pytest.raises(ValueError, match="split content changed"):
        replay_reconstruction_split(dataset, manifest)
    new_manifest = create_reconstruction_split(dataset, seed=7)
    sample_id = dataset[0].sample_id
    before, after = manifest["samples"][sample_id], new_manifest["samples"][sample_id]
    assert before["ordered_cover_sha256"] == after["ordered_cover_sha256"]
    assert before["encoder_input_sha256"] != after["encoder_input_sha256"]


def test_ordered_link_depths_on_chain_and_multiple_parent_branch():
    from QuantumGrav import ordered_link_depths

    chain = dense(3, [(0, 1), (1, 2)])
    branch = dense(6, [(0, 1), (1, 3), (2, 3), (3, 4)])
    assert [depth.tolist() for depth in ordered_link_depths(chain)] == [[0, 1, 2], [2, 1, 0]]
    assert [depth.tolist() for depth in ordered_link_depths(branch)] == [
        [0, 1, 0, 2, 3, 0], [3, 2, 2, 1, 0, 0],
    ]


def test_supervised_features_preserve_units_order_masks_and_manifest(tmp_path):
    path, group = write_store(tmp_path)
    values = np.arange(28, dtype=np.float64).reshape(4, 7)
    values[0, :3] = [3.0, np.nan, np.inf]
    values[0, 6] = np.inf
    flags = np.ones(values.shape, dtype=np.uint8)
    flags[0, 2] = 0
    flags[0, 6] = 8
    group.create_array("measurement", data=values)
    group.create_array("measured", data=flags)
    columns = {"measurement": "measured", "node_label": None}
    dataset = ReconstructionDataset([path], tmp_path, supervised_features=columns)
    batch = next(iter(DataLoader(dataset, batch_size=2)))
    assert batch.feature_target.tolist() == [
        [0, 1], [0, 2], [3, 0], [7, 7], [8, 8], [9, 9], [10, 10],
    ]
    assert batch.feature_mask.tolist() == [[False, True], [False, True]] + [[True, True]] * 5
    assert torch.all(batch.x == 1)

    manifest = create_reconstruction_split(dataset, seed=7)
    replay_reconstruction_split(dataset, manifest)
    group["measurement"][0, 2] = 500  # Still masked, so this value is unconsumed.
    replay_reconstruction_split(dataset, manifest)
    group["measured"][0, 2] = 1
    with pytest.raises(ValueError, match="node_supervision_sha256"):
        replay_reconstruction_split(dataset, manifest)
    group["measured"][0, 2] = 0
    group["measurement"][0, 0] = 42
    with pytest.raises(ValueError, match="node_supervision_sha256"):
        replay_reconstruction_split(dataset, manifest)

    group["measurement"][0, 0] = np.inf
    with pytest.raises(ValueError, match="unmasked feature 'measurement' must be finite"):
        dataset[0]
    group["measured"][0, 0] = 2
    with pytest.raises(ValueError, match="feature mask 'measured' must be binary"):
        dataset[0]
    with pytest.raises(ValueError, match="feature 'absent'"):
        ReconstructionDataset([path], tmp_path, supervised_features={"absent": None})
