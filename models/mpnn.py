import dgl
from torch import nn

from .mpnn_layers import EdgeMPNN, MLP, NodeMPNN


class MPNNEncoder(nn.Module):
    """Graph encoder composed of NodeMPNN and optional EdgeMPNN blocks."""

    def __init__(
        self,
        node_dim,
        edge_dim,
        num_layers,
        delta=2.0,
        mlp_ratio=4,
        drop=0.0,
        drop_path=0.0,
        share_weights=True,
        use_edge_mpnn=True,
        out_dim=None,
        project_edge_features=True,
    ):
        super(MPNNEncoder, self).__init__()
        self.num_layers = num_layers
        self.use_edge_mpnn = use_edge_mpnn
        self.share_weights = share_weights
        self.project_edge_features = project_edge_features

        if out_dim is None:
            out_dim = node_dim

        self.hidden_dim = out_dim

        if node_dim != self.hidden_dim:
            self.node_proj = nn.Linear(node_dim, self.hidden_dim)
        else:
            self.node_proj = nn.Identity()

        if use_edge_mpnn:
            if project_edge_features:
                if edge_dim != self.hidden_dim:
                    self.edge_proj = nn.Linear(edge_dim, self.hidden_dim)
                else:
                    self.edge_proj = nn.Identity()
            else:
                if edge_dim != self.hidden_dim:
                    raise ValueError(
                        f"edge_dim ({edge_dim}) must equal hidden_dim ({self.hidden_dim}) "
                        "when project_edge_features=False"
                    )
                self.edge_proj = nn.Identity()
        else:
            if edge_dim != self.hidden_dim:
                self.edge_proj = nn.Linear(edge_dim, self.hidden_dim)
            else:
                self.edge_proj = nn.Identity()

        internal_node_dim_for_mpnn_layers = self.hidden_dim
        internal_edge_dim_for_mpnn_layers = self.hidden_dim
        if share_weights:
            self.node_mpnns = nn.ModuleList([
                NodeMPNN(internal_node_dim_for_mpnn_layers, internal_edge_dim_for_mpnn_layers, delta, mlp_ratio, drop, drop_path),
                NodeMPNN(internal_node_dim_for_mpnn_layers, internal_edge_dim_for_mpnn_layers, delta, mlp_ratio, drop, drop_path),
            ])
            if use_edge_mpnn:
                self.edge_mpnns = nn.ModuleList([
                    EdgeMPNN(internal_node_dim_for_mpnn_layers, internal_edge_dim_for_mpnn_layers, mlp_ratio, drop, drop_path),
                    EdgeMPNN(internal_node_dim_for_mpnn_layers, internal_edge_dim_for_mpnn_layers, mlp_ratio, drop, drop_path),
                ])
        else:
            self.node_mpnns = nn.ModuleList([
                NodeMPNN(internal_node_dim_for_mpnn_layers, internal_edge_dim_for_mpnn_layers, delta, mlp_ratio, drop, drop_path)
                for _ in range(num_layers)
            ])
            if use_edge_mpnn:
                self.edge_mpnns = nn.ModuleList([
                    EdgeMPNN(internal_node_dim_for_mpnn_layers, internal_edge_dim_for_mpnn_layers, mlp_ratio, drop, drop_path)
                    for _ in range(num_layers)
                ])

        self.final_proj = nn.Linear(self.hidden_dim, out_dim) if self.hidden_dim != out_dim else nn.Identity()
        self.post_norm = nn.LayerNorm(out_dim)
        self.pool = dgl.nn.AvgPooling()
        self.linear = MLP(1, out_dim, 0, out_dim, nn.LayerNorm, True)

    def forward(self, g, h_node, h_edge_initial):
        h_node = self.node_proj(h_node)
        h_edge = self.edge_proj(h_edge_initial) if self.edge_proj is not None else h_edge_initial

        if self.use_edge_mpnn:
            h_edge = self.edge_mpnns[0](h_edge)

        h_node = self.node_mpnns[0](g, h_node, h_edge)
        for i in range(1, self.num_layers):
            layer_idx = min(i, 1) if self.share_weights else i
            if self.use_edge_mpnn:
                h_edge = self.edge_mpnns[layer_idx](h_edge)
            h_node = self.node_mpnns[layer_idx](g, h_node, h_edge)

        h_node = self.final_proj(h_node)
        h_node = self.post_norm(h_node)
        h_global = self.linear(self.pool(g, h_node))
        return h_node, h_edge, h_global
