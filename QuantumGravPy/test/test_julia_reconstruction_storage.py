"""Check the real Julia writer against the Python reconstruction reader."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest
import torch
import zarr
from torch_geometric.loader import DataLoader

from QuantumGrav import ReconstructionDataset, batch_to_link_targets


@pytest.fixture
def julia_reconstruction_store(tmp_path, project_root):
    julia = os.environ.get("QUANTUMGRAV_JULIA") or shutil.which("julia")
    if julia is None:
        pytest.fail("Julia integration requires Julia on PATH or QUANTUMGRAV_JULIA.")
    project = os.environ.get("QUANTUMGRAV_JULIA_PROJECT") or project_root.parent / "QuantumGrav.jl"
    path = tmp_path / "julia-covers.zarr"
    script = Path(__file__).with_name("write_reconstruction_fixture.jl")
    subprocess.run(
        [julia, "--startup-file=no", f"--project={project}", str(script), str(path)],
        check=True,
        timeout=300,
    )
    return path


@pytest.mark.julia_integration
def test_julia_writer_to_python_reconstruction(julia_reconstruction_store, tmp_path):
    path = julia_reconstruction_store
    group = zarr.open_group(path, mode="r")
    links = group["link_matrix"]
    assert links.shape == (4, 7, 7)
    assert links[0, 0, 1] == 1
    assert links[0, 1, 0] == 0
    assert links[0, 6, 6] == 9
    assert group["atomcount"][:].tolist() == [3, 4, 1, 5]

    dataset = ReconstructionDataset(
        [path], tmp_path, node_features=("node_label",), encoder_connectivity="adjacency"
    )
    assert len(dataset) == 4
    assert [sample.num_nodes for sample in dataset] == [3, 4, 1, 5]
    batch = next(iter(DataLoader(dataset, batch_size=4)))
    assert batch.ptr.tolist() == [0, 3, 7, 8, 13]
    assert batch.link_edge_index.tolist() == [[0, 1, 3, 3, 4, 5], [1, 2, 4, 5, 6, 6]]
    assert batch.edge_index.tolist() == [[0, 0, 1, 3, 3, 3, 4, 5], [1, 2, 2, 4, 5, 6, 6, 6]]
    assert batch.x.flatten().tolist() == [1, 2, 3, 8, 9, 10, 11, 15, 22, 23, 24, 25, 26]
    assert batch.sample_id == [f"{path.resolve()}#{i}" for i in range(4)]

    targets = batch_to_link_targets(batch)
    assert [tuple(target.shape) for target in targets] == [(3, 3), (4, 4), (1, 1), (5, 5)]
    expected = [[(0, 1), (1, 2)], [(0, 1), (0, 2), (1, 3), (2, 3)], [], []]
    for target, edges in zip(targets, expected, strict=True):
        want = torch.zeros_like(target)
        for source, destination in edges:
            want[source, destination] = True
        torch.testing.assert_close(target, want)
