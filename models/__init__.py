from dataclasses import dataclass
from typing import Any, Dict

from .brep_mae import BRepMAE
from .pretrain_model import PreModel
from .gcn import GCN
from .mpnn import MPNNEncoder

HAS_MPNN = True

__all__ = ["BRepMAE", "PreModel", "GCN", "MPNNEncoder", "ModelConfig", "build_model"]


@dataclass
class ModelConfig:
    num_features: int = 10
    edge_attr_dim: int = 14
    aabb_raw_dim: int = 6
    mask_rate: float = 0.8

    num_hidden: int = 256
    num_layers: int = 4
    encoder: str = "mpnn"
    decoder: str = "mpnn"

    @classmethod
    def from_args(cls, args) -> "ModelConfig":
        values: Dict[str, Any] = {}
        for name in cls.__dataclass_fields__:
            if hasattr(args, name):
                values[name] = getattr(args, name)
        return cls(**values)


def build_model(config: ModelConfig):
    if not isinstance(config, ModelConfig):
        raise TypeError("build_model expects a ModelConfig instance.")

    return BRepMAE(
        in_dim=config.num_features,
        num_hidden=config.num_hidden,
        num_layers=config.num_layers,
        num_dec_layers=2,
        activation="prelu",
        feat_drop=0.1,
        residual=False,
        norm=None,
        encoder_type=config.encoder,
        decoder_type=config.decoder,
        mask_rate=config.mask_rate,
        original_feat_dim=config.num_features,
        nhead=4,
        nhead_out=1,
        attn_drop=0.0,
        negative_slope=0.2,
        loss_fn="mse",
        lam=1.0,
        grid_shape=(7, 10, 10),
        grid_encoder_dim=64,
        edge_attr_dim=config.edge_attr_dim,
        edge_grid_shape=(12, 10),
        node_embed_dim=64,
        grid_embed_dim=128,
        aabb_raw_dim=config.aabb_raw_dim,
        aabb_embed_dim=64,
        use_virtual_node=True,
        feat_weight=0.12,
        grid_weight=0.36,
        aabb_weight=0.12,
        intermediate_loss_weight=0.4,
        final_rec_loss_weight=1.0,
        coord_weight=0.4,
        normal_weight=0.3,
        mask_weight=0.3,
        alpha_normal=2.0,
        use_mse_for_normal=False,
        use_sce_for_normal=False,
        use_mse_for_coords=True,
        edge_feat_mode="full",
        delta=1.0,
        mlp_ratio=4,
        drop=0.0,
        drop_path=0.1,
        share_weights=True,
        use_edge_mpnn=True,
        fp_node_attr_emb=64,
        fp_edge_attr_emb=64,
        fp_edge_grid_emb=64,
    )
