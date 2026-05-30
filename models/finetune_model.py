import torch
import torch.nn as nn


class FinetuneWrapper(nn.Module):
    """Wrap a pretrained encoder for downstream classification."""

    def __init__(
        self,
        encoder,
        hidden_dim,
        num_classes=25,
        feature_processor=None,
        encoder_type='gcn',
        use_virtual_node: bool = True,
        classification_level: str = 'node',
        fusion_dim: int = 256,
        head_type: str = 'mlp3',
        head_hidden_dim: int = 1024,
        head_dropout: float = 0.5,
    ):
        super().__init__()

        self.encoder = encoder
        self.head_type = head_type.lower()
        self.head_hidden_dim = head_hidden_dim
        self.head_dropout = head_dropout
        self.classification_head = self._build_classification_head(hidden_dim, num_classes)

        self.feature_processor = feature_processor
        self.encoder_type = encoder_type
        self.use_virtual_node = use_virtual_node
        self.classification_level = classification_level
        self.fusion_dim = fusion_dim
        if self.use_virtual_node:
            self.virtual_node_token = nn.Embedding(1, fusion_dim)
            edge_dim = getattr(feature_processor, 'edge_out_dim', 128) if feature_processor else 128
            self.virtual_edge_token = nn.Embedding(1, edge_dim)

    def _build_classification_head(self, hidden_dim: int, num_classes: int) -> nn.Module:
        if self.head_type == 'linear':
            return nn.Linear(hidden_dim, num_classes)

        if self.head_type == 'mlp2':
            return nn.Sequential(
                nn.Linear(hidden_dim, self.head_hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(p=self.head_dropout),
                nn.Linear(self.head_hidden_dim, num_classes),
            )

        if self.head_type == 'mlp3':
            return nn.Sequential(
                nn.Linear(hidden_dim, 1024),
                nn.ReLU(inplace=True),
                nn.Dropout(p=self.head_dropout),
                nn.Linear(1024, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(p=self.head_dropout),
                nn.Linear(256, num_classes),
            )

        raise ValueError(f"Unsupported head_type: {self.head_type}. Choose from: linear, mlp2, mlp3")

    def _add_virtual_nodes(self, g, node_feat_processed, edge_feat_processed=None):
        if not self.use_virtual_node:
            return node_feat_processed, edge_feat_processed

        num_real_nodes = g.num_nodes()
        num_subgraphs = g.batch_size
        nodes_per_subgraph = g.batch_num_nodes()
        g.add_nodes(num_subgraphs)
        is_virtual_mask = torch.zeros(g.num_nodes(), dtype=torch.bool, device=g.device)
        is_virtual_mask[num_real_nodes:] = True
        g.ndata['is_virtual'] = is_virtual_mask
        virtual_node_feats = self.virtual_node_token.weight.expand(num_subgraphs, -1)
        node_feat_processed = torch.cat([node_feat_processed, virtual_node_feats], dim=0)

        if edge_feat_processed is not None:
            virtual_edges_src = []
            virtual_edges_dst = []
            virtual_edge_feats = []

            for i in range(num_subgraphs):
                virtual_node_id = num_real_nodes + i
                start_node = sum(nodes_per_subgraph[:i]) if i > 0 else 0
                end_node = start_node + nodes_per_subgraph[i]
                real_nodes_in_subgraph = list(range(start_node, end_node))
                virtual_edges_src.extend([virtual_node_id] * len(real_nodes_in_subgraph))
                virtual_edges_dst.extend(real_nodes_in_subgraph)
                virtual_edges_src.extend(real_nodes_in_subgraph)
                virtual_edges_dst.extend([virtual_node_id] * len(real_nodes_in_subgraph))
                num_virtual_edges = 2 * len(real_nodes_in_subgraph)
                virtual_edge_feat = self.virtual_edge_token.weight.expand(num_virtual_edges, -1)
                virtual_edge_feats.append(virtual_edge_feat)

            if virtual_edge_feats:
                virtual_edge_feats = torch.cat(virtual_edge_feats, dim=0)
                g.add_edges(virtual_edges_src, virtual_edges_dst)
                if g.num_edges() > len(virtual_edges_src):
                    edge_feat_processed = torch.cat([edge_feat_processed, virtual_edge_feats], dim=0)
                else:
                    edge_feat_processed = virtual_edge_feats

        return node_feat_processed, edge_feat_processed

    def forward(self, g, x):
        node_feat_for_encoder = x
        edge_feat_for_encoder = None

        if self.feature_processor is not None:
            node_feat_for_encoder, edge_feat_for_encoder = self.feature_processor(g)
        node_feat_for_encoder, edge_feat_for_encoder = self._add_virtual_nodes(
            g,
            node_feat_for_encoder,
            edge_feat_for_encoder,
        )

        if self.encoder_type == 'mpnn':
            h, _, _ = self.encoder(g, node_feat_for_encoder, edge_feat_for_encoder)
        else:
            h = self.encoder(g, node_feat_for_encoder)

        if not isinstance(h, torch.Tensor):
            raise TypeError("Encoder output must be a Tensor for classification")

        if self.classification_level == 'node':
            if self.use_virtual_node and 'is_virtual' in g.ndata:
                real_node_idx = torch.where(~g.ndata['is_virtual'])[0]
                h_for_classification = h[real_node_idx]
            else:
                h_for_classification = h
        elif self.classification_level == 'graph':
            if 'is_virtual' in g.ndata:
                virtual_node_idx = torch.where(g.ndata['is_virtual'])[0]
                h_for_classification = h[virtual_node_idx]
            else:
                h_for_classification = torch.mean(h, dim=0, keepdim=True)
        else:
            raise ValueError(f"Unsupported classification_level: {self.classification_level}")

        logits = self.classification_head(h_for_classification)
        return logits
