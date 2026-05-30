import torch
import torch.nn as nn
import dgl

from .pretrain_model import PreModel
from .feature_encoder import FeatureProcessor

class BRepMAE(PreModel):
    """
    BRep Masked Auto-Encoder model.

    This model wraps the core PreModel engine and uses a FeatureProcessor
    to encode and fuse multiple raw features (basic, UV-grid, AABB)
    before passing them to the encoder.
    """
    def __init__(
            self,
            in_dim,
            num_hidden,
            num_layers,
            nhead,
            nhead_out,
            activation,
            feat_drop,
            attn_drop,
            negative_slope,
            residual,
            norm,
            encoder_type,
            decoder_type,
            num_dec_layers,
            original_feat_dim,
            mask_rate,
            loss_fn,
            lam,
            grid_shape,
            grid_encoder_dim,
            edge_attr_dim,
            edge_grid_shape,
            aabb_raw_dim,
            aabb_embed_dim,
            node_embed_dim,
            grid_embed_dim,
            # Loss Weights
            feat_weight,
            grid_weight,
            aabb_weight,
            intermediate_loss_weight,
            final_rec_loss_weight,
            coord_weight,
            normal_weight,
            mask_weight,
            alpha_normal,
            use_mse_for_normal,
            use_sce_for_normal,
            use_mse_for_coords,
            use_virtual_node: bool = True,
            **kwargs
         ):
        self.original_in_dim = in_dim
        self.node_embed_dim = node_embed_dim
        self.grid_embed_dim = grid_embed_dim
        self.aabb_embed_dim = aabb_embed_dim
        self.fusion_dim = self.node_embed_dim + self.grid_embed_dim + self.aabb_embed_dim
        self.grid_shape = grid_shape
        self.aabb_raw_dim = aabb_raw_dim
        self.use_virtual_node = use_virtual_node

        fp_node_attr_emb = kwargs.get('fp_node_attr_emb', 64)
        fp_node_grid_emb = kwargs.get('fp_node_grid_emb', self.grid_embed_dim)
        fp_node_aabb_emb = kwargs.get('fp_node_aabb_emb', self.aabb_embed_dim)
        fp_edge_attr_emb = kwargs.get('fp_edge_attr_emb', 64)
        fp_edge_grid_emb = kwargs.get('fp_edge_grid_emb', 64)
        edge_feat_mode = kwargs.get('edge_feat_mode', 'full')

        local_feature_processor = FeatureProcessor(
            node_attr_dim=self.original_in_dim,
            edge_attr_dim=edge_attr_dim,
            node_grid_shape=self.grid_shape,
            edge_grid_shape=edge_grid_shape,
            node_attr_emb=fp_node_attr_emb,
            node_grid_emb=fp_node_grid_emb,
            node_aabb_raw_dim=self.aabb_raw_dim,
            node_aabb_emb=fp_node_aabb_emb,
            edge_attr_emb=fp_edge_attr_emb,
            edge_grid_emb=fp_edge_grid_emb,
            edge_feat_mode=edge_feat_mode,
        )
        actual_input_edge_dim_for_mpnn = local_feature_processor.edge_out_dim

        super(BRepMAE, self).__init__(
            in_dim=self.fusion_dim,
            num_hidden=num_hidden,
            num_layers=num_layers,
            nhead=nhead,
            nhead_out=nhead_out,
            activation=activation,
            feat_drop=feat_drop,
            attn_drop=attn_drop,
            negative_slope=negative_slope,
            residual=residual,
            norm=norm,
            encoder_type=encoder_type,
            decoder_type=decoder_type,
            num_dec_layers=num_dec_layers,
            original_feat_dim=original_feat_dim,
            mask_rate=mask_rate,
            loss_fn=loss_fn,
            lam=lam,
            grid_shape=grid_shape,
            fusion_dim=self.fusion_dim,
            aabb_raw_dim=aabb_raw_dim,
            # Loss Weights
            feat_weight=feat_weight,
            grid_weight=grid_weight,
            aabb_weight=aabb_weight,
            intermediate_loss_weight=intermediate_loss_weight,
            final_rec_loss_weight=final_rec_loss_weight,
            coord_weight=coord_weight,
            normal_weight=normal_weight,
            mask_weight=mask_weight,
            alpha_normal=alpha_normal,
            use_mse_for_normal=use_mse_for_normal,
            use_sce_for_normal=use_sce_for_normal,
            use_mse_for_coords=use_mse_for_coords,
            processed_edge_dim_for_encoder=actual_input_edge_dim_for_mpnn,
            **kwargs
        )

        self.feature_processor = local_feature_processor

        if self.use_virtual_node:
            self.virtual_node_token = nn.Embedding(1, self.fusion_dim)
            self.virtual_edge_token = nn.Embedding(1, self.feature_processor.edge_out_dim)

    def forward(self, g, x, targets=None):
        g.ndata['original_feat'] = x.clone()

        if isinstance(g, dgl.DGLGraph) and 'grid' in g.ndata:
            g.ndata['original_grid'] = g.ndata['grid'].clone()

        if isinstance(g, dgl.DGLGraph) and 'aabb_params_norm' in g.ndata:
            aabb_params_for_encoding = g.ndata['aabb_params_norm']
        else:
            aabb_params_for_encoding = None

        if isinstance(g, dgl.DGLGraph):
            if aabb_params_for_encoding is not None:
                g.ndata['aabb_features_input_to_processor'] = aabb_params_for_encoding
            elif 'aabb_features_input_to_processor' in g.ndata:
                del g.ndata['aabb_features_input_to_processor']

        node_feat_processed, edge_feat_processed = self.feature_processor(g)
        x_fused_original = node_feat_processed.clone().detach()

        if self.use_virtual_node:
            num_real_nodes = g.num_nodes()
            num_subgraphs = g.batch_size
            nodes_per_subgraph = g.batch_num_nodes()

            g.add_nodes(num_subgraphs)
            is_virtual_mask = torch.zeros(g.num_nodes(), dtype=torch.bool, device=g.device)
            is_virtual_mask[num_real_nodes:] = True
            g.ndata['is_virtual'] = is_virtual_mask

            virtual_node_feats = self.virtual_node_token.weight.expand(num_subgraphs, -1)
            node_feat_processed = torch.cat([node_feat_processed, virtual_node_feats], dim=0)

            new_src, new_dst = [], []
            node_offset = 0
            for i in range(num_subgraphs):
                num_nodes_in_subg = nodes_per_subgraph[i]
                real_node_ids = torch.arange(node_offset, node_offset + num_nodes_in_subg, device=g.device)
                virtual_node_id = num_real_nodes + i

                new_src.append(real_node_ids)
                new_dst.append(torch.full_like(real_node_ids, fill_value=virtual_node_id))
                new_src.append(torch.full_like(real_node_ids, fill_value=virtual_node_id))
                new_dst.append(real_node_ids)

                node_offset += num_nodes_in_subg

            g.add_edges(torch.cat(new_src), torch.cat(new_dst))

            if edge_feat_processed is not None:
                num_new_edges = g.num_edges() - edge_feat_processed.shape[0]
                virtual_edge_feats = self.virtual_edge_token.weight.expand(num_new_edges, -1)
                edge_feat_processed = torch.cat([edge_feat_processed, virtual_edge_feats], dim=0)

        loss, loss_components, feat_rec, grid_rec, enc_edge_feat_out, mask_nodes = super(BRepMAE, self).forward(
            g,
            node_feat_processed,
            targets=targets,
            edge_feat=edge_feat_processed,
            x_fused_original=x_fused_original
        )

        return loss, loss_components, feat_rec, grid_rec, enc_edge_feat_out, mask_nodes 
