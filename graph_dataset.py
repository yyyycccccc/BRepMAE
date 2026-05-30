import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import dgl
import torch
from torch.utils.data import DataLoader, Dataset

REQUIRED_NODE_FEATURES = ("feat", "grid_local_norm", "aabb_params_norm")


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    name: str
    data_dir: str
    partition_dir: str
    label_dir: Optional[str] = None
    checkpoint_dir: str = "checkpoints"

    @property
    def dgl_dir(self) -> Path:
        return Path(self.data_dir) / "dgl_graphs"

    @property
    def attr_stat_path(self) -> Path:
        return Path(self.data_dir) / "attr_stat.json"


DATASET_REGISTRY = {
    "combined_pretrain": DatasetSpec(
        key="combined_pretrain",
        name="pretrain_combined",
        data_dir="data/pretrain_5_5_5",
        partition_dir="data/pretrain_partitions/combined",
        checkpoint_dir="checkpoints/pretrain_5",
    ),
    "mfinstseg": DatasetSpec(
        key="mfinstseg",
        name="mfinstseg",
        data_dir="data/data_MFInstseg/aag_with_aabb_face_norm",
        partition_dir="data/pretrain_partitions/MFInstSeg",
        label_dir="data/data_MFInstseg/labels",
        checkpoint_dir="checkpoints/pretrain_mfinstseg",
    ),
    "cadsynth": DatasetSpec(
        key="cadsynth",
        name="dataset-CADSynth",
        data_dir="data/dataset-CADSynth/aag",
        partition_dir="data/pretrain_partitions/CADSynth",
        label_dir="data/dataset-CADSynth/labels",
        checkpoint_dir="checkpoints/pretrain_dataset-CADSynth",
    ),
    "mfcad2": DatasetSpec(
        key="mfcad2",
        name="mfcad2",
        data_dir="data/MFCAD2",
        partition_dir="data/pretrain_partitions/mfcad2",
        label_dir="data/MFCAD2/labels",
        checkpoint_dir="checkpoints/pretrain_mfcad2",
    ),
}


def dataset_choices() -> list[str]:
    return list(DATASET_REGISTRY.keys())


def get_dataset_spec(dataset: str) -> DatasetSpec:
    key = dataset.lower()
    if key not in DATASET_REGISTRY:
        raise ValueError(f"Unsupported dataset '{dataset}'. Available: {', '.join(dataset_choices())}")
    return DATASET_REGISTRY[key]


def _load_file_list(partition_file: Path, allow_missing: bool = False) -> list[str]:
    if not partition_file.exists():
        if allow_missing:
            return []
        raise FileNotFoundError(f"Partition file not found: {partition_file}")
    return [line.strip() for line in partition_file.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_dataset_dir_map(partition_dir: Path) -> dict[str, str]:
    map_path = partition_dir / "dataset_dirs.json"
    if not map_path.exists():
        return {}
    return json.loads(map_path.read_text(encoding="utf-8"))


def _build_stem_index(dgl_dir: Path) -> dict[str, Path]:
    return {path.stem: path for path in dgl_dir.rglob("*.dgl")}


def _to_int(value):
    text = str(value)
    return int(text) if text.lstrip("+-").isdigit() else None


def _empty_node_labels(num_nodes: int) -> torch.Tensor:
    return torch.full((num_nodes,), -1, dtype=torch.long)


class BRepGraphDataset(Dataset):
    def __init__(
        self,
        dgl_dir,
        file_list: Sequence[str],
        label_dir: Optional[str] = None,
        dataset_dir_map: Optional[dict[str, str]] = None,
    ):
        self.dgl_dir = Path(dgl_dir)
        self.label_dir = Path(label_dir) if label_dir else None
        self.dataset_dir_map = dataset_dir_map or {}
        self._stem_indexes: dict[Path, dict[str, Path]] = {}
        self.graph_files = [self._resolve_graph_file(entry) for entry in file_list]
        if not self.graph_files:
            raise RuntimeError(f"No DGL graphs resolved under {self.dgl_dir}")

    def __len__(self):
        return len(self.graph_files)

    def __getitem__(self, idx):
        graph_path = self.graph_files[idx]
        graphs, _ = dgl.load_graphs(str(graph_path))
        graph = graphs[0]
        graph_name = graph_path.stem

        missing = [key for key in REQUIRED_NODE_FEATURES if key not in graph.ndata]
        if missing:
            raise KeyError(f"Graph {graph_name} missing node features: {missing}")
        if len(graph.edata) == 0:
            raise ValueError(f"Graph {graph_name} has no edge features")

        node_feat = graph.ndata["feat"]
        label = self._load_label(graph_name, graph.num_nodes())
        return (graph, node_feat, label) if label is not None else (graph, node_feat)

    def _stem_index_for(self, dgl_dir: Path) -> dict[str, Path]:
        if dgl_dir not in self._stem_indexes:
            self._stem_indexes[dgl_dir] = _build_stem_index(dgl_dir)
        return self._stem_indexes[dgl_dir]

    def _resolve_graph_file(self, entry: str) -> Path:
        if "|" in entry:
            dataset_name, graph_name = [part.strip() for part in entry.split("|", 1)]
            dataset_dir = self.dataset_dir_map.get(dataset_name)
            if not dataset_dir:
                raise KeyError(f"Missing dataset_dirs.json entry for dataset '{dataset_name}'")
            graph_path = self._find_graph_by_stem(Path(dataset_dir), graph_name)
        else:
            graph_path = self.dgl_dir / f"{entry}.dgl"
            if not graph_path.exists():
                graph_path = self._stem_index_for(self.dgl_dir).get(entry)

        if graph_path is None or not graph_path.exists():
            raise FileNotFoundError(f"Cannot resolve graph '{entry}'")
        return graph_path

    def _find_graph_by_stem(self, dgl_dir: Path, stem: str) -> Optional[Path]:
        direct = dgl_dir / f"{stem}.dgl"
        if direct.exists():
            return direct
        return self._stem_index_for(dgl_dir).get(stem)

    def _load_label(self, graph_name: str, num_nodes: int):
        if self.label_dir is None:
            return None

        label_path = self.label_dir / f"{graph_name}.json"
        if not label_path.exists():
            return _empty_node_labels(num_nodes)

        label_data = json.loads(label_path.read_text(encoding="utf-8"))
        if isinstance(label_data, dict) and "graph_label" in label_data:
            return torch.tensor(int(label_data["graph_label"]), dtype=torch.long)
        if isinstance(label_data, dict):
            label_data = label_data.get("labels", label_data)

        if _is_legacy_segmentation_label(label_data):
            return _parse_legacy_segmentation_label(label_data, num_nodes)
        if isinstance(label_data, list):
            return _parse_dense_node_label(label_data, num_nodes)

        return _empty_node_labels(num_nodes)


def _is_legacy_segmentation_label(label_data) -> bool:
    return isinstance(label_data, list) and bool(label_data) and isinstance(label_data[0], list) and len(label_data[0]) == 2


def _parse_legacy_segmentation_label(label_data, num_nodes: int) -> torch.Tensor:
    label = _empty_node_labels(num_nodes)
    label_info = label_data[0][1]
    seg_labels = label_info.get("seg") if isinstance(label_info, dict) else None
    if not isinstance(seg_labels, dict):
        return label

    for node_idx_str, label_val in seg_labels.items():
        node_idx = _to_int(node_idx_str)
        if node_idx is not None and 0 <= node_idx < num_nodes:
            label[node_idx] = int(label_val)
    return label


def _parse_dense_node_label(label_data, num_nodes: int) -> torch.Tensor:
    label = _empty_node_labels(num_nodes)
    for i, label_val in enumerate(label_data[:num_nodes]):
        if isinstance(label_val, (int, float)):
            label[i] = int(label_val)
    return label


class GraphCollator:
    def __call__(self, batch):
        batch = [item for item in batch if item is not None]
        if not batch:
            return None

        if len(batch[0]) == 3:
            graphs, node_feats, labels = zip(*batch)
        else:
            graphs, node_feats = zip(*batch)
            labels = None

        batched_graph = dgl.batch(graphs)
        batched_node_feats = torch.cat(node_feats, dim=0)
        targets = {
            "features": batched_node_feats,
            "grid": torch.cat([g.ndata["grid_local_norm"] for g in graphs], dim=0),
            "aabb_params": torch.cat([g.ndata["aabb_params_norm"] for g in graphs], dim=0),
        }
        node_idx = torch.arange(batched_graph.num_nodes())
        return batched_graph, batched_node_feats, targets, _batch_labels(labels), node_idx, None, None


def _batch_labels(labels):
    if labels is None:
        return None
    if labels[0].dim() == 0:
        return torch.stack(labels)
    return torch.cat(labels, dim=0)


def _create_dataset_loader(
    dataset: str,
    split: str,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    require_labels: bool = False,
):
    spec = get_dataset_spec(dataset)
    partition_dir = Path(spec.partition_dir)
    file_list = _load_file_list(partition_dir / f"{split}.txt", allow_missing=(split == "test"))
    if not file_list and split == "test":
        return None

    if require_labels and spec.label_dir is None:
        raise ValueError(f"Dataset '{dataset}' has no label_dir configured for finetuning")

    dataset_obj = BRepGraphDataset(
        dgl_dir=spec.dgl_dir,
        file_list=file_list,
        label_dir=spec.label_dir if require_labels else None,
        dataset_dir_map=_load_dataset_dir_map(partition_dir),
    )
    return DataLoader(
        dataset_obj,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=GraphCollator(),
        pin_memory=num_workers > 0,
    )


def create_pretrain_dataloaders(dataset: str, batch_size: int, num_workers: int):
    train_loader = _create_dataset_loader(dataset, "train", batch_size, True, num_workers, require_labels=False)
    val_loader = _create_dataset_loader(dataset, "val", batch_size, False, num_workers, require_labels=False)
    return train_loader, val_loader


def create_finetune_dataloaders(dataset: str, batch_size: int, num_workers: int):
    train_loader = _create_dataset_loader(dataset, "train", batch_size, True, num_workers, require_labels=True)
    val_loader = _create_dataset_loader(dataset, "val", batch_size, False, num_workers, require_labels=True)
    test_loader = _create_dataset_loader(dataset, "test", batch_size, False, num_workers, require_labels=True)
    return train_loader, val_loader, test_loader


__all__ = [
    "DatasetSpec",
    "dataset_choices",
    "get_dataset_spec",
    "create_pretrain_dataloaders",
    "create_finetune_dataloaders",
]
