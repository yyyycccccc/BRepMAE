import torch
import torch.nn as nn


class UVGridEncoder(nn.Module):
    """Encode node UV-grid features into a fixed-size embedding."""

    def __init__(self, in_channels=7, hidden_dim=128):
        super(UVGridEncoder, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim // 4, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(hidden_dim // 4),
            nn.Mish(),
            nn.Conv2d(hidden_dim // 4, hidden_dim // 2, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(hidden_dim // 2),
            nn.Mish(),
            nn.Conv2d(hidden_dim // 2, hidden_dim, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.Mish(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1),
        )

    def forward(self, grid_feat):
        return self.conv(grid_feat)


class EdgeGridEncoder(nn.Module):
    """Encode edge UV-grid features into a fixed-size embedding."""

    def __init__(self, in_channels=12, seq_len=None, hidden_dim=64):
        super(EdgeGridEncoder, self).__init__()
        self.seq_len = seq_len
        self.conv1d = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )

    def forward(self, edge_grid):
        x = self.conv1d(edge_grid)
        return x.squeeze(-1)


class FeatureProcessor(nn.Module):
    """Encode and fuse raw node and edge features for the encoder."""

    def __init__(
        self,
        node_attr_dim=10,
        edge_attr_dim=14,
        node_grid_shape=(7, 10, 10),
        edge_grid_shape=(12, 10),
        node_attr_emb=64,
        edge_attr_emb=64,
        node_grid_emb=128,
        edge_grid_emb=64,
        node_aabb_raw_dim=6,
        node_aabb_emb=64,
        edge_feat_mode: str = "full",
    ):
        super(FeatureProcessor, self).__init__()

        self.edge_feat_mode = edge_feat_mode.lower()
        if self.edge_feat_mode not in ("full", "geom_only"):
            raise ValueError(f"Unsupported edge_feat_mode: {edge_feat_mode}. Choose from: full, geom_only")

        self.edge_attr_emb_dim = edge_attr_emb
        self.node_attr_encoder = nn.Sequential(
            nn.Linear(node_attr_dim, node_attr_emb),
            nn.LayerNorm(node_attr_emb),
        )
        self.node_grid_encoder = UVGridEncoder(
            in_channels=node_grid_shape[0],
            hidden_dim=node_grid_emb,
        )
        self.node_aabb_raw_dim = node_aabb_raw_dim
        self.node_aabb_encoder = nn.Sequential(
            nn.Linear(node_aabb_raw_dim, 128),
            nn.ReLU(),
            nn.LayerNorm(128),
            nn.Linear(128, node_aabb_emb),
        )
        self.edge_attr_encoder = nn.Sequential(
            nn.Linear(edge_attr_dim, edge_attr_emb),
            nn.LayerNorm(edge_attr_emb),
        )
        if isinstance(edge_grid_shape, (list, tuple)) and len(edge_grid_shape) == 1:
            edge_grid_shape = (edge_grid_shape[0], None)

        self.edge_grid_encoder = EdgeGridEncoder(
            in_channels=edge_grid_shape[0],
            seq_len=edge_grid_shape[1] if isinstance(edge_grid_shape, (list, tuple)) and len(edge_grid_shape) > 1 else None,
            hidden_dim=edge_grid_emb,
        )

        self.node_out_dim = node_attr_emb + node_grid_emb + node_aabb_emb
        self.edge_out_dim = edge_attr_emb + edge_grid_emb
        self.node_attr_dim = node_attr_dim
        self.edge_attr_dim = edge_attr_dim
        self.node_grid_shape = node_grid_shape
        self.edge_grid_shape = edge_grid_shape

    def forward(self, g):
        node_attr = g.ndata['feat']
        node_attr_emb = self.node_attr_encoder(node_attr)

        node_grid_input = g.ndata['grid_local_norm']
        node_grid_emb_final = self.node_grid_encoder(node_grid_input)

        node_aabb_input = g.ndata['aabb_params_norm']
        node_aabb_emb_encoded = self.node_aabb_encoder(node_aabb_input)
        h_node = torch.cat([node_attr_emb, node_grid_emb_final, node_aabb_emb_encoded], dim=1)

        edge_grid = g.edata['grid']
        edge_grid_emb = self.edge_grid_encoder(edge_grid)

        if self.edge_feat_mode == "full":
            edge_attr = g.edata['feat']
            edge_attr_emb = self.edge_attr_encoder(edge_attr)
        else:
            edge_attr_emb = torch.zeros(
                (edge_grid_emb.shape[0], self.edge_attr_emb_dim),
                device=edge_grid_emb.device,
                dtype=edge_grid_emb.dtype,
            )

        h_edge = torch.cat([edge_attr_emb, edge_grid_emb], dim=1)
        return h_node, h_edge
