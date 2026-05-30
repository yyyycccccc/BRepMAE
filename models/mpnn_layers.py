import torch
from timm.models.layers import DropPath
from torch import nn


class MLP(nn.Module):
    """Multi-layer perceptron with optional normalization on the output."""

    def __init__(
        self,
        num_layers,
        input_dim,
        hidden_dim,
        output_dim,
        norm=nn.BatchNorm1d,
        last_norm=False,
        act=nn.ReLU,
    ):
        super(MLP, self).__init__()
        self.linear_or_not = True
        self.num_layers = num_layers
        self.output_dim = output_dim
        self.norm = norm
        self.last_norm = last_norm
        self.act = act()

        if num_layers < 1:
            raise ValueError("num_layers must be positive")
        if num_layers == 1:
            self.linear = nn.Linear(input_dim, output_dim)
        else:
            self.linear_or_not = False
            self.linears = torch.nn.ModuleList()
            self.norms = torch.nn.ModuleList()
            self.linears.append(nn.Linear(input_dim, hidden_dim, bias=False))
            self.norms.append(self.norm(hidden_dim))
            for _ in range(num_layers - 2):
                self.linears.append(nn.Linear(hidden_dim, hidden_dim, bias=False))
                self.norms.append(self.norm(hidden_dim))
            self.linears.append(nn.Linear(hidden_dim, output_dim))

        if self.last_norm:
            self.post_norm = self.norm(output_dim)

        for module in self.modules():
            self.weights_init(module)

    def weights_init(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.kaiming_uniform_(module.weight.data)
            if module.bias is not None:
                module.bias.data.fill_(0.0)

    def forward(self, x):
        if self.linear_or_not:
            out = self.linear(x)
            return self.post_norm(out) if self.last_norm and hasattr(self, 'post_norm') else out

        h = x
        for i in range(self.num_layers - 1):
            h = self.act(self.norms[i](self.linears[i](h)))
        out = self.linears[-1](h)
        return self.post_norm(out) if self.last_norm and hasattr(self, 'post_norm') else out


class Scale(nn.Module):
    """Learnable per-channel scale."""

    def __init__(self, dim, init_value=1.0, trainable=True):
        super().__init__()
        self.scale = nn.Parameter(init_value * torch.ones(dim), requires_grad=trainable)

    def forward(self, x):
        return x * self.scale


def scale_amplification(h, D, delta):
    return h * (torch.log(D + 1) / delta)


def scale_attenuation(h, D, delta):
    return h * (delta / torch.log(D + 1))


class PNAConvTower(nn.Module):
    """Single PNA tower used by the node update block."""

    def __init__(self, in_size, out_size, delta, dropout=0.0, edge_feat_size=0):
        super(PNAConvTower, self).__init__()
        self.aggregators = [self.aggregate_sum, self.aggregate_max]
        self.scalers = [self.scale_identity, scale_amplification, scale_attenuation]
        self.in_size = in_size
        self.out_size = out_size
        self.delta = delta
        self.edge_feat_size = edge_feat_size
        self.M = nn.Linear(2 * in_size + edge_feat_size, in_size)
        self.U = nn.Linear((len(self.aggregators) * len(self.scalers) + 1) * in_size, out_size)
        self.norm_drop = nn.Sequential(nn.BatchNorm1d(out_size), nn.Dropout(dropout))

    @staticmethod
    def aggregate_sum(h):
        return torch.sum(h, dim=1)

    @staticmethod
    def aggregate_max(h):
        return torch.max(h, dim=1)[0]

    @staticmethod
    def scale_identity(h, D=None, delta=None):
        return h

    def reduce_func(self, nodes):
        msg = nodes.mailbox['msg']
        h = torch.cat([aggregator(msg) for aggregator in self.aggregators], dim=1)
        return {'h_neigh': h}

    def message(self, edges):
        f = torch.cat([edges.src['h'], edges.dst['h'], edges.data['a']], dim=-1)
        return {'msg': self.M(f)}

    def forward(self, graph, node_feat, edge_feat=None):
        with graph.local_scope():
            graph.ndata['h'] = node_feat
            graph.edata['a'] = edge_feat
            graph.update_all(self.message, self.reduce_func)
            h_agg_concatenated = graph.ndata['h_neigh']
            degrees = graph.in_degrees().to(node_feat.device).float().clamp(min=1).unsqueeze(1)
            agg_results = torch.chunk(h_agg_concatenated, len(self.aggregators), dim=1)

            scaled_results = []
            for h_agg in agg_results:
                for scaler in self.scalers:
                    scaled_results.append(scaler(h_agg, D=degrees, delta=self.delta))
            h_scaled_and_concatenated = torch.cat(scaled_results, dim=1)
            h_final_cat = torch.cat([node_feat, h_scaled_and_concatenated], dim=-1)
            h = self.U(h_final_cat)
            return self.norm_drop(h)


class EdgeMPNN(nn.Module):
    """Edge update block."""

    def __init__(self, node_dim, edge_dim, mlp_ratio=4, drop=0.0, drop_path=0.0):
        super(EdgeMPNN, self).__init__()
        self.proj = MLP(1, edge_dim, 0, edge_dim)
        self.norm_drop = nn.Sequential(
            nn.BatchNorm1d(edge_dim if not isinstance(edge_dim, tuple) else edge_dim[0]),
            nn.Dropout(drop),
        )
        self.norm1 = nn.LayerNorm(edge_dim)
        self.drop_path1 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.layer_scale1 = Scale(dim=edge_dim)
        self.res_scale1 = Scale(dim=edge_dim)
        self.norm2 = nn.LayerNorm(edge_dim)
        self.mlp = MLP(2, edge_dim, edge_dim * mlp_ratio, edge_dim, nn.LayerNorm, nn.GELU)
        self.drop_path2 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.layer_scale2 = Scale(dim=edge_dim)
        self.res_scale2 = Scale(dim=edge_dim)

    def forward(self, he):
        he = self.norm1(he)
        he = self.proj(he)
        he_res1 = he
        x = self.norm1(he)
        x = self.proj(x)
        x = self.norm_drop(x)
        x = self.res_scale1(he_res1) + self.drop_path1(self.layer_scale1(x))
        he_res2 = x
        x = self.norm2(x)
        x = self.mlp(x)
        return self.res_scale2(he_res2) + self.drop_path2(self.layer_scale2(x))


class NodeMPNN(nn.Module):
    """Node update block."""

    def __init__(self, node_dim, edge_dim, delta, mlp_ratio=4, drop=0.0, drop_path=0.0):
        super(NodeMPNN, self).__init__()
        self.norm1 = nn.LayerNorm(node_dim)
        self.conv = PNAConvTower(
            in_size=node_dim,
            out_size=node_dim,
            delta=delta,
            dropout=drop,
            edge_feat_size=edge_dim,
        )
        self.drop_path1 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.layer_scale1 = Scale(dim=node_dim)
        self.res_scale1 = Scale(dim=node_dim)
        self.norm2 = nn.LayerNorm(node_dim)
        self.mlp = MLP(2, node_dim, node_dim * mlp_ratio, node_dim, nn.LayerNorm, nn.GELU)
        self.drop_path2 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.layer_scale2 = Scale(dim=node_dim)
        self.res_scale2 = Scale(dim=node_dim)

    def forward(self, g, h, he):
        h_res = self.res_scale1(h) + self.layer_scale1(self.drop_path1(self.conv(g, self.norm1(h), he)))
        return self.res_scale2(h_res) + self.layer_scale2(self.drop_path2(self.mlp(self.norm2(h_res))))
