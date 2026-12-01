"""Adapter for the sample-first padded Zarr reconstruction schema."""

import heapq
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import torch
import zarr
from torch_geometric.data import Batch, Data

from .dataset_ondisk import QGDataset

RECONSTRUCTION_SCHEMA = "qg-reconstruction-padded-v1"
RECONSTRUCTION_ORDERING = "topological-stored-row-tiebreak"
MATRIX_ORIENTATION = "source_row_destination_column"
_MATRIX_NAMES = ("link_matrix", "adjacency_matrix")


class ReconstructionDataset(QGDataset):
    """Load Zarr samples as PyG graphs with separate encoder and target edges.

    See the dataset documentation for the required Zarr group attributes and arrays.
    Raw samples are validated on read and no processed cache is used.
    """

    def __init__(
        self,
        input: Sequence[str | Path],
        output: str | Path,
        *,
        node_features: Sequence[str] = (),
        supervised_features: Mapping[str, str | None] | None = None,
        encoder_connectivity: str = "links",
        float_type: torch.dtype = torch.float32,
    ):
        self.stores = {}
        if not input:
            raise ValueError("Provide at least one reconstruction Zarr store.")
        if encoder_connectivity not in ("links", "adjacency"):
            raise ValueError("encoder_connectivity must be 'links' or 'adjacency'.")
        if isinstance(node_features, str):
            raise ValueError("node_features must be a sequence of Zarr field names.")
        self.node_features = tuple(node_features)
        if any(not isinstance(name, str) or not name for name in self.node_features):
            raise ValueError("node_features must contain nonempty Zarr field names.")
        if len(set(self.node_features)) != len(self.node_features):
            raise ValueError("node_features must not contain duplicate field names.")
        if supervised_features is not None and (
            not isinstance(supervised_features, Mapping)
            or any(
                not isinstance(name, str) or not name
                or (mask is not None and (not isinstance(mask, str) or not mask))
                for name, mask in supervised_features.items()
            )
        ):
            raise ValueError("supervised_features must map Zarr column names to mask names or None.")
        self.supervised_features = dict(supervised_features or {})
        if not float_type.is_floating_point:
            raise ValueError("float_type must be floating point.")
        self.encoder_connectivity = encoder_connectivity
        self.output = output
        if Path(self.processed_dir).exists():
            raise ValueError(
                f"Unexpected reconstruction processed cache at {self.processed_dir}. "
                "Use a fresh output directory to read the raw Zarr stores."
            )
        super().__init__(
            list(input), output, reader=self._read_sample, float_type=float_type
        )

    @property
    def has_process(self) -> bool:
        # PyG otherwise creates the processed directory even for raw QGDataset reads.
        return False

    @property
    def processed_dir(self) -> str:
        return str(Path(self.output).resolve() / f"processed-{RECONSTRUCTION_SCHEMA}")

    def map_index(self, idx: int) -> tuple[str | Path, int]:
        original_idx = idx
        size = len(self)
        if idx < 0:
            idx += size
        if not 0 <= idx < size:
            raise IndexError(
                f"Reconstruction sample index {original_idx} is out of range for {size} samples."
            )
        return super().map_index(idx)

    def _get_store_group(self, file: str | Path) -> tuple[zarr.storage.LocalStore, zarr.Group]:
        if file not in self.stores:
            store = zarr.storage.LocalStore(file, read_only=True)
            try:
                group = zarr.open_group(store, mode="r")
            except Exception:
                store.close()
                raise
            self.stores[file] = (store, group)
        return self.stores[file]

    def _get_num_samples_per_file(self, filepath: str | Path) -> int:
        with zarr.storage.LocalStore(filepath, read_only=True) as store:
            group = zarr.open_group(store, mode="r")
            return self._validate_schema(group, str(filepath))

    def _validate_schema(self, group: zarr.Group, location: str) -> int:
        for attr, expected in (
            ("schema", RECONSTRUCTION_SCHEMA),
            ("matrix_orientation", MATRIX_ORIENTATION),
        ):
            if group.attrs.get(attr) != expected:
                raise ValueError(f"{location}: set Zarr group attribute {attr!r} to {expected!r}.")

        counts = group.get("atomcount")
        if not isinstance(counts, zarr.Array) or counts.ndim != 1 or counts.dtype.kind not in "iu":
            raise ValueError(f"{location}: atomcount must be a rank-one integer array.")
        sample_count = counts.shape[0]
        if sample_count == 0:
            raise ValueError(f"{location}: atomcount must contain at least one sample.")

        width = None
        for name in _MATRIX_NAMES:
            array = group.get(name)
            if array is None:
                continue
            if (
                not isinstance(array, zarr.Array)
                or array.ndim != 3
                or array.shape[0] != sample_count
                or array.shape[1] != array.shape[2]
                or array.shape[1] == 0
                or array.dtype.kind not in "biuf"
            ):
                raise ValueError(
                    f"{location}: {name} must be a numeric or Boolean [samples, Nmax, Nmax] array."
                )
            if width is not None and array.shape[1] != width:
                raise ValueError(f"{location}: link_matrix and adjacency_matrix need the same Nmax.")
            width = array.shape[1]
        if width is None:
            raise ValueError(f"{location}: supply link_matrix, adjacency_matrix, or both.")

        for name in self.node_features:
            array = group.get(name)
            if (
                not isinstance(array, zarr.Array)
                or array.ndim not in (2, 3)
                or array.shape[:2] != (sample_count, width)
                or array.dtype.kind not in "biuf"
                or (array.ndim == 3 and array.shape[2] == 0)
            ):
                raise ValueError(
                    f"{location}: feature {name!r} must be numeric with shape "
                    "[samples, Nmax] or [samples, Nmax, channels]."
                )
        for name, mask_name in self.supervised_features.items():
            array = group.get(name)
            if (
                not isinstance(array, zarr.Array)
                or array.shape != (sample_count, width)
                or array.dtype.kind not in "iuf"
            ):
                raise ValueError(
                    f"{location}: supervised feature {name!r} must be a real [samples, Nmax] array."
                )
            if mask_name is not None:
                mask = group.get(mask_name)
                if (
                    not isinstance(mask, zarr.Array)
                    or mask.shape != array.shape
                    or mask.dtype.kind not in "biu"
                ):
                    raise ValueError(
                        f"{location}: mask {mask_name!r} for {name!r} must be a Boolean "
                        "or binary integer [samples, Nmax] array."
                    )
        return sample_count

    def _read_sample(
        self,
        group: zarr.Group,
        idx: int,
        float_type: torch.dtype,
        _int_type: torch.dtype,
        _validate_data: bool,
    ) -> Data:
        # The QGDataset reader hook supplies the local index and the opened store.
        sample_id = f"{Path(group.store.root).resolve()}#{idx}"
        count = int(group["atomcount"][idx])
        width = next(group[name].shape[1] for name in _MATRIX_NAMES if name in group)
        if not 1 <= count <= width:
            raise ValueError(f"{sample_id}: atomcount {count} must be in [1, {width}].")

        matrices = {}
        for name in _MATRIX_NAMES:
            if name in group:
                matrix = np.asarray(group[name][idx, :count, :count])
                if not np.all((matrix == 0) | (matrix == 1)):
                    raise ValueError(f"{sample_id}: {name} must contain finite binary values.")
                matrices[name] = matrix.astype(bool)

        links = matrices.get("link_matrix")
        adjacency = matrices.get("adjacency_matrix")
        reference = links if links is not None else adjacency
        permutation = _topological_order(reference, sample_id)
        axes = np.ix_(permutation, permutation)
        if links is not None:
            links = links[axes]
            reachable, covers = _closure_and_covers(links)
            if not np.array_equal(links, covers):
                raise ValueError(f"{sample_id}: link_matrix contains a redundant edge.")
            if adjacency is not None and not np.array_equal(adjacency[axes], reachable):
                raise ValueError(f"{sample_id}: adjacency_matrix and link_matrix disagree on reachability.")
        else:
            adjacency = adjacency[axes]
            reachable, covers = _closure_and_covers(adjacency)
            if not np.array_equal(adjacency, reachable):
                raise ValueError(f"{sample_id}: adjacency_matrix must be the transitive closure.")

        features = []
        for name in self.node_features:
            values = np.asarray(group[name][idx, :count])[permutation].reshape(count, -1)
            feature = torch.from_numpy(values.astype(np.float64)).to(dtype=float_type)
            if not bool(torch.isfinite(feature).all()):
                raise ValueError(f"{sample_id}: feature {name!r} must contain finite values.")
            features.append(feature)
        x = torch.cat(features, dim=1) if features else torch.ones((count, 1), dtype=float_type)
        link_edge_index = torch.from_numpy(np.stack(np.nonzero(covers))).long()
        encoder_edges = covers if self.encoder_connectivity == "links" else reachable
        sample = Data(
            x=x,
            edge_index=torch.from_numpy(np.stack(np.nonzero(encoder_edges))).long(),
            link_edge_index=link_edge_index,
            num_nodes=count,
            sample_id=sample_id,
            node_permutation=torch.tensor(permutation, dtype=torch.long),
        )
        if self.supervised_features:
            targets, masks = [], []
            for name, mask_name in self.supervised_features.items():
                values = np.asarray(group[name][idx, :count])[permutation]
                valid = ~np.isnan(values)
                if mask_name is not None:
                    raw_mask = np.asarray(group[mask_name][idx, :count])[permutation]
                    if not np.all((raw_mask == 0) | (raw_mask == 1)):
                        raise ValueError(f"{sample_id}: feature mask {mask_name!r} must be binary.")
                    valid &= raw_mask.astype(bool)
                target = torch.from_numpy(np.where(valid, values, 0).astype(np.float64))
                target = target.to(dtype=float_type)
                if not bool(torch.isfinite(target).all()):
                    raise ValueError(
                        f"{sample_id}: unmasked feature {name!r} must be finite in {float_type}."
                    )
                targets.append(target)
                masks.append(torch.from_numpy(valid))
            sample.feature_target = torch.stack(targets, dim=1)
            sample.feature_mask = torch.stack(masks, dim=1)
        return sample


def ordered_link_depths(links: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return exact past and future depths in edge-count units for a completed cover."""
    if links.ndim != 2 or links.shape[0] != links.shape[1] or links.dtype != torch.bool:
        raise ValueError("Ordered links must be a square Boolean matrix.")
    edges = links.nonzero().tolist()
    size = len(links)
    past, future = [0] * size, [0] * size
    for source, dest in edges:
        if source >= dest:
            raise ValueError("Ordered links must point forward in topological order.")
        past[dest] = max(past[dest], past[source] + 1)
    for source, dest in reversed(edges):
        future[source] = max(future[source], future[dest] + 1)
    return (
        torch.tensor(past, dtype=torch.long, device=links.device),
        torch.tensor(future, dtype=torch.long, device=links.device),
    )


def _topological_order(matrix: np.ndarray, sample_id: str) -> list[int]:
    """Break ties by stored row number and retain an already topological order."""
    indegrees = matrix.sum(axis=0)
    ready = np.flatnonzero(indegrees == 0).tolist()
    heapq.heapify(ready)
    permutation = []
    while ready:
        source = heapq.heappop(ready)
        permutation.append(source)
        for dest in np.flatnonzero(matrix[source]):
            indegrees[dest] -= 1
            if indegrees[dest] == 0:
                heapq.heappush(ready, int(dest))
    if len(permutation) != len(matrix):
        raise ValueError(f"{sample_id}: causal matrix contains a cycle.")
    return permutation


def _closure_and_covers(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute reachability and its transitive reduction in topological order."""
    reachable = np.zeros_like(matrix)
    covers = np.zeros_like(matrix)
    for source in reversed(range(len(matrix))):
        for dest in np.flatnonzero(matrix[source]):
            if not reachable[source, dest]:
                covers[source, dest] = True
                reachable[source, dest] = True
                reachable[source] |= reachable[dest]
    return reachable, covers


def batch_to_link_targets(batch: Batch) -> list[torch.Tensor]:
    """Return one unpadded dense Boolean Hasse matrix per graph in PyG order."""
    edges = getattr(batch, "link_edge_index", None)
    if edges is None:
        raise ValueError(
            "Batch is missing link_edge_index. Rebuild it from raw Zarr with ReconstructionDataset."
        )
    ptr = getattr(batch, "ptr", None)
    if (
        not isinstance(ptr, torch.Tensor)
        or ptr.dtype != torch.long
        or ptr.ndim != 1
        or ptr.numel() < 2
        or ptr[0] != 0
        or ptr[-1] != batch.num_nodes
        or torch.any(ptr[1:] <= ptr[:-1])
    ):
        raise ValueError("Batch ptr must delimit a nonempty sequence of nonempty graphs.")
    if (
        not isinstance(edges, torch.Tensor)
        or edges.dtype != torch.long
        or edges.ndim != 2
        or edges.shape[0] != 2
    ):
        raise ValueError("Batch link_edge_index must be a long tensor with shape [2, E].")
    if edges.device != ptr.device:
        raise ValueError("Batch ptr and link_edge_index must be on the same device.")
    if torch.any((edges < 0) | (edges >= ptr[-1])):
        raise ValueError("Batch link_edge_index contains out-of-range endpoints.")
    source, dest = edges
    graph = torch.bucketize(source.contiguous(), ptr[1:], right=True)
    if torch.any(graph != torch.bucketize(dest.contiguous(), ptr[1:], right=True)):
        raise ValueError("Batch link_edge_index contains a cross-graph edge.")
    if torch.any(source >= dest):
        raise ValueError("Batch link_edge_index must point forward in topological node order.")

    offsets = ptr.tolist()
    targets = []
    for i, (start, end) in enumerate(zip(offsets, offsets[1:])):
        target = torch.zeros((end - start, end - start), dtype=torch.bool, device=edges.device)
        in_graph = graph == i
        target[source[in_graph] - start, dest[in_graph] - start] = True
        targets.append(target)
    return targets
