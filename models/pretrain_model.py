from typing import Optional
import torch
import torch.nn as nn
from functools import partial
import numpy as np

from .gat import GAT
from .gcn import GCN

from .losses import sce_loss, UVGridLoss


from .mpnn import MPNNEncoder
HAS_MPNN = True

class MLPDecoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, num_layers: int, activation: str, dropout_rate: float = 0.1):
        super().__init__()
        layers = []
        
        act_fn = None
        if activation == 'relu':
            act_fn = nn.ReLU()
        elif activation == 'gelu':
            act_fn = nn.GELU()
        elif activation == 'prelu':
            act_fn = nn.PReLU()
        elif activation == 'leaky_relu':
            act_fn = nn.LeakyReLU(negative_slope=0.2) 
        else:
            raise ValueError(f"Unsupported activation: {activation} in MLPDecoder")

        if num_layers == 1:
            layers.append(nn.Linear(in_dim, out_dim))
        else:
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(act_fn)
            if dropout_rate > 0:
                layers.append(nn.Dropout(dropout_rate))
            
            for _ in range(num_layers - 2):
                layers.append(nn.Linear(hidden_dim, hidden_dim))
                layers.append(act_fn)
                if dropout_rate > 0:
                    layers.append(nn.Dropout(dropout_rate))
            
            layers.append(nn.Linear(hidden_dim, out_dim))
            
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        return self.mlp(x)



class UVGridDecoder(nn.Module):
    def __init__(self, codeword_dim=256, grid_points=100, output_features=7):
        super().__init__()
        self.codeword_dim = codeword_dim
        self.grid_points = grid_points
        self.fold1_out_dim = 64
        self.output_features = output_features

        num_pts_per_dim = int(np.sqrt(grid_points))
        if num_pts_per_dim * num_pts_per_dim != grid_points:
            raise ValueError(f"grid_points ({grid_points}) must be a perfect square for simple 2D grid generation.")

        u_coords = torch.linspace(0.0, 1.0, num_pts_per_dim)
        v_coords = torch.linspace(0.0, 1.0, num_pts_per_dim)
        u_mesh, v_mesh = torch.meshgrid(u_coords, v_coords, indexing='ij')
        self.grid_2d = torch.stack((u_mesh.flatten(), v_mesh.flatten()), dim=1)
        self.stage1_mlp = nn.Sequential(
            nn.Linear(codeword_dim + 2, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, self.fold1_out_dim),
        )

        self.stage2_mlp = nn.Sequential(
            nn.Linear(codeword_dim + self.fold1_out_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, self.output_features),
        )

    def forward(self, folding_latent_code):
        N, _ = folding_latent_code.shape
        
        if self.grid_2d.device != folding_latent_code.device:
            self.grid_2d = self.grid_2d.to(folding_latent_code.device)
        expanded_codeword_mlp1 = folding_latent_code.unsqueeze(1).expand(N, self.grid_points, self.codeword_dim)
        expanded_grid_2d_mlp1 = self.grid_2d.unsqueeze(0).expand(N, self.grid_points, 2)
        concat_mlp1 = torch.cat([expanded_codeword_mlp1, expanded_grid_2d_mlp1], dim=2)
        fold1_output = self.stage1_mlp(concat_mlp1.view(N * self.grid_points, -1))
        fold1_output_reshaped = fold1_output.view(N, self.grid_points, self.fold1_out_dim)
        expanded_codeword_mlp2 = folding_latent_code.unsqueeze(1).expand(N, self.grid_points, self.codeword_dim)
        concat_mlp2 = torch.cat([expanded_codeword_mlp2, fold1_output_reshaped], dim=2)
        fold2_output = self.stage2_mlp(concat_mlp2.view(N * self.grid_points, -1))
        num_pts_per_dim = int(np.sqrt(self.grid_points))
        final_features_flat = fold2_output
        output_reshaped = final_features_flat.view(N, num_pts_per_dim, num_pts_per_dim, self.output_features)
        output_permuted = output_reshaped.permute(0, 3, 1, 2)

        return output_permuted

def setup_module(m_type, enc_dec, in_dim, num_hidden, out_dim, num_layers, dropout, activation, residual, norm, nhead, nhead_out, attn_drop, negative_slope=0.2, concat_out=True, **kwargs) -> nn.Module:
    if enc_dec == "encoder": 
        if m_type.lower() == "gat":
            mod = GAT(
                in_dim=in_dim,
                num_hidden=num_hidden,
                out_dim=out_dim,
                num_layers=num_layers,
                nhead=nhead,
                nhead_out=nhead_out,
                concat_out=concat_out,
                activation=activation,
                feat_drop=dropout,
                attn_drop=attn_drop,
                negative_slope=negative_slope,
                residual=residual,
                norm=norm,
                encoding=(enc_dec == "encoding"),
            )
        elif m_type.lower() == "gcn":
            mod = GCN(
                in_dim=in_dim,
                num_hidden=num_hidden,
                out_dim=out_dim,
                num_layers=num_layers,
                dropout=dropout,
                activation=activation,
                residual=residual,
                norm=norm,
                encoding=(enc_dec == "encoding"),
            )
        elif m_type.lower() == "mpnn":
            actual_mpnn_edge_in_dim = kwargs.get('mpnn_actual_edge_in_dim', num_hidden)
            mpnn_args = {
                "delta": kwargs.get('delta', 1.0),
                "mlp_ratio": kwargs.get('mlp_ratio', 4),
                "drop": kwargs.get('drop', 0.),
                "drop_path": kwargs.get('drop_path', 0.1),
                "share_weights": kwargs.get('share_weights', True),
                "use_edge_mpnn": kwargs.get('use_edge_mpnn', True)
            }
            
            return MPNNEncoder(
                node_dim=in_dim,
                edge_dim=actual_mpnn_edge_in_dim,
                num_layers=num_layers,
                out_dim=out_dim,
                **mpnn_args
            )
        else:
            raise NotImplementedError(f"Encoder type {m_type} not supported.")
    
    elif enc_dec == "decoder": 
        if m_type.lower() == "gat":
            mod = GAT(
                in_dim=in_dim, 
                num_hidden=num_hidden, 
                out_dim=out_dim, 
                num_layers=num_layers,
                nhead=nhead,
                nhead_out=nhead_out,
                activation=activation,
                feat_drop=dropout, 
                attn_drop=attn_drop,
                negative_slope=negative_slope,
                residual=residual,
                norm=norm,
                concat_out=concat_out, 
                encoding=False 
            )
            return mod
        elif m_type.lower() == "gcn":
            mod = GCN(
                in_dim=in_dim,
                num_hidden=num_hidden,
                out_dim=out_dim,
                num_layers=num_layers,
                dropout=dropout,
                activation=activation,
                residual=residual,
                norm=norm,
                encoding=False 
            )
            return mod
        elif m_type.lower() == "mpnn":
            actual_mpnn_edge_in_dim = kwargs.get('mpnn_actual_edge_in_dim', num_hidden)
            mpnn_args = {
                "delta": kwargs.get('delta', 1.0),
                "mlp_ratio": kwargs.get('mlp_ratio', 4),
                "drop": kwargs.get('drop', 0.),
                "drop_path": kwargs.get('drop_path', 0.1),
                "share_weights": kwargs.get('share_weights', True),
                "use_edge_mpnn": kwargs.get('use_edge_mpnn', True)
            }
        mod = MPNNEncoder(
            node_dim=in_dim,
                edge_dim=actual_mpnn_edge_in_dim, 
                out_dim=out_dim, 
            num_layers=num_layers,
                **mpnn_args
        )
        return mod
    else:
        raise NotImplementedError(f"Decoder GNN type {m_type} not supported for direct setup via setup_module.")
    return mod

class PreModel(nn.Module):
    def __init__(
            self,
            in_dim: int, 
            num_hidden: int,
            num_layers: int,
            nhead: int,
            nhead_out: int,
            activation: str,
            feat_drop: float,
            attn_drop: float,
            negative_slope: float,
            residual: bool,
            norm: Optional[str],
            encoder_type: str,
            decoder_type: str,
            num_dec_layers: int,
            original_feat_dim: int,
            mask_rate: float,
            loss_fn: str, 
            lam: float,
            grid_shape: tuple,
            feat_weight: float,
            grid_weight: float,
            aabb_weight: float,
            intermediate_loss_weight: float,
            final_rec_loss_weight: float,
            coord_weight: float,
            normal_weight: float,
            mask_weight: float,
            alpha_normal: float,
            use_mse_for_normal: bool,
            use_sce_for_normal: bool,
            use_mse_for_coords: bool,
            fusion_dim: int,
            aabb_raw_dim: int,
            processed_edge_dim_for_encoder: Optional[int] = None, 
            **kwargs, 
         ):
        super(PreModel, self).__init__()
        self.mask_rate = mask_rate
        self._output_hidden_size = num_hidden
        self._num_layers = num_layers
        self._encoder_type = encoder_type
        self._activation_name = activation 
        self._feat_drop = feat_drop
        self._attn_drop = attn_drop
        self._residual = residual
        self._norm = norm
        self._nhead = nhead
        self._nhead_out = nhead_out
        self._negative_slope = negative_slope
        self._loss_fn = loss_fn
        self._lam = lam
        self.num_dec_layers = num_dec_layers
        self.original_feat_dim = original_feat_dim
        self.feat_weight = feat_weight
        self.grid_weight = grid_weight
        self.aabb_weight = aabb_weight
        self.intermediate_loss_weight = intermediate_loss_weight
        self.final_rec_loss_weight = final_rec_loss_weight
        self.coord_weight = coord_weight
        self.normal_weight = normal_weight
        self.mask_weight = mask_weight
        self.use_mse_for_coords = use_mse_for_coords
        self.use_sce_for_normal = use_sce_for_normal
        
        self.fusion_dim = fusion_dim
        self.aabb_raw_dim = aabb_raw_dim
        self.processed_edge_dim_for_encoder = processed_edge_dim_for_encoder

        self.decoder_type = decoder_type

        self.hidden_dim = num_hidden 
        self.in_dim = in_dim 

        self.grid_shape = grid_shape 

        self.enc_mask_token = nn.Parameter(torch.zeros(1, in_dim)) 
        nn.init.xavier_uniform_(self.enc_mask_token)
        
        encoder_kwargs = {
            "num_layers": self._num_layers,
            "mpnn_actual_edge_in_dim": self.processed_edge_dim_for_encoder, 
            **kwargs 
        }
        self.encoder = setup_module(
            m_type=self._encoder_type,
            enc_dec="encoder",
            in_dim=self.in_dim, 
            num_hidden=self.hidden_dim,
            out_dim=self.hidden_dim, 
            activation=self._activation_name, 
            residual=self._residual,
            norm=self._norm,
            nhead=self._nhead,
            nhead_out=self._nhead_out,
            attn_drop=self._attn_drop,
            negative_slope=self._negative_slope,
            dropout=self._feat_drop,
            **encoder_kwargs
        )

        decoder_kwargs = {
            "num_layers": self.num_dec_layers, 
            "mpnn_actual_edge_in_dim": self.hidden_dim,
            "project_edge_features": False,
             **kwargs
        }
        
        self.grid_points_total = self.grid_shape[1] * self.grid_shape[2]
        self.fused_feature_decoder = setup_module(
            m_type=self.decoder_type,
            enc_dec="decoder",
            in_dim=self.hidden_dim, 
            num_hidden=self.hidden_dim, 
            out_dim=self.fusion_dim, 
            activation=self._activation_name,
            residual=self._residual,
            norm=self._norm,
            nhead=self._nhead,
            nhead_out=self._nhead_out,
            attn_drop=self._attn_drop,
            negative_slope=self._negative_slope,
            dropout=self._feat_drop,
            **decoder_kwargs
        )
        self.basic_feature_decoder = MLPDecoder(
            in_dim=self.fusion_dim,
            hidden_dim=128, 
            out_dim=self.original_feat_dim, 
            num_layers=2, 
            activation=self._activation_name,
            dropout_rate=self._feat_drop if self._feat_drop > 0 else 0.1
        )
        self.grid_decoder = UVGridDecoder(
            codeword_dim=self.fusion_dim,
            grid_points=self.grid_shape[1] * self.grid_shape[2],
            output_features=self.grid_shape[0],
        )
        aabb_dec_mlp_hidden = max(self.aabb_raw_dim * 2, 64)
        self.aabb_decoder = nn.Sequential(
            nn.Linear(self.fusion_dim, aabb_dec_mlp_hidden),
            self.activation_fn(),
            nn.Dropout(self._feat_drop if self._feat_drop > 0 else 0.1),
            nn.Linear(aabb_dec_mlp_hidden, self.aabb_raw_dim)
        )
        self.feat_loss_fn = nn.MSELoss()
        self.grid_loss_fn = UVGridLoss(
            coord_weight=self.coord_weight,
            normal_weight=self.normal_weight,
            mask_weight=self.mask_weight,
            use_sce_for_normal=use_sce_for_normal,
            alpha_normal=alpha_normal,
            mask_channel_idx=self.grid_shape[0]-1,
            use_mse_for_coords=self.use_mse_for_coords,
            use_mse_for_normal=use_mse_for_normal
        )
        self.aabb_loss_fn = nn.MSELoss()
        if self._loss_fn == "sce":
            self.intermediate_criterion = partial(sce_loss, alpha=self._lam)
        else:
            self.intermediate_criterion = nn.MSELoss()

        self.reconstruct_basic_feat = (hasattr(self, 'basic_feature_decoder') and self.basic_feature_decoder is not None)
        
        self.reconstruct_grid = (hasattr(self, 'grid_decoder') and self.grid_decoder is not None) \
                                and self.grid_weight > 0 \
                                and self.final_rec_loss_weight > 0

        self.reconstruct_aabb = (hasattr(self, 'aabb_decoder') and self.aabb_decoder is not None) \
                                and self.aabb_weight > 0 \
                                and self.final_rec_loss_weight > 0
        
    def activation_fn(self):
        if self._activation_name == 'relu':
            return nn.ReLU()
        elif self._activation_name == 'gelu':
            return nn.GELU()
        elif self._activation_name == 'prelu':
            return nn.PReLU()
        elif self._activation_name == 'leaky_relu':
            return nn.LeakyReLU(negative_slope=self._negative_slope)
        else:
            raise ValueError(f"Unsupported activation: {self._activation_name}")

    def forward(self, g, x, targets=None, edge_feat=None, x_fused_original=None):
        loss, loss_components, feat_rec, grid_rec, enc_out_edge_feat, mask_nodes = self.mask_attr_prediction(
            g, x, targets=targets, edge_feat=edge_feat, x_fused_original=x_fused_original
        )
        return loss, loss_components, feat_rec, grid_rec, enc_out_edge_feat, mask_nodes

    def mask_attr_prediction(self, g, x, targets, edge_feat=None, x_fused_original=None):
        use_x = x 

        graph_for_encoder, features_for_encoder, mask_indices_info = self.encoding_mask_noise(g, use_x, self.mask_rate)
        mask_nodes, keep_nodes, token_nodes = mask_indices_info
        enc_out_feat = None
        enc_out_edge_feat = None 

        if self._encoder_type == "mpnn":
            if hasattr(self.encoder, 'forward') and 'h_edge_initial' in self.encoder.forward.__code__.co_varnames:
                encoder_outputs = self.encoder(graph_for_encoder, features_for_encoder, edge_feat)
                enc_out_feat = encoder_outputs[0] 
                enc_out_edge_feat = encoder_outputs[1] 
            else:
                enc_out_feat = self.encoder(graph_for_encoder, features_for_encoder)
                enc_out_edge_feat = edge_feat 
        else: 
            enc_out_feat = self.encoder(graph_for_encoder, features_for_encoder)
            enc_out_edge_feat = edge_feat 

        encoder_rep = enc_out_feat.clone() 
        
        grid_rec = None
        loss_intermediate = torch.tensor(0.0, device=encoder_rep.device) 
        x_fused_rec = None 
        if self.decoder_type.lower() == "mpnn":
            sffd_output_tuple = self.fused_feature_decoder(graph_for_encoder, encoder_rep, enc_out_edge_feat)
        else:
            sffd_output_tuple = self.fused_feature_decoder(graph_for_encoder, encoder_rep)
        x_fused_rec = sffd_output_tuple[0] if isinstance(sffd_output_tuple, tuple) else sffd_output_tuple
        
        if x_fused_rec is None:
            raise RuntimeError("fused_feature_decoder returned None fused features.")
        if x_fused_original is not None and self.intermediate_loss_weight > 0:
            if self.mask_rate == 0:
                if self.use_virtual_node:
                    real_nodes_idx = torch.where(~graph_for_encoder.ndata['is_virtual'])[0]
                    target_for_intermediate_loss = x_fused_original
                    pred_for_intermediate_loss = x_fused_rec[real_nodes_idx]
                else:
                    target_for_intermediate_loss = x_fused_original
                    pred_for_intermediate_loss = x_fused_rec 
                if pred_for_intermediate_loss.shape[0] != target_for_intermediate_loss.shape[0]:
                    raise ValueError(
                        "Intermediate reconstruction target/prediction size mismatch: "
                        f"pred={pred_for_intermediate_loss.shape[0]}, target={target_for_intermediate_loss.shape[0]}"
                    )
            else:
                target_for_intermediate_loss = x_fused_original[mask_nodes]
                pred_for_intermediate_loss = x_fused_rec[mask_nodes]
                
            loss_intermediate = self.intermediate_criterion(pred_for_intermediate_loss, target_for_intermediate_loss)

        feat_rec_basic = None
        grid_rec = None
        feat_rec_aabb = None 
        feat_rec_basic = self.basic_feature_decoder(x_fused_rec)
        if feat_rec_basic is None:
            raise RuntimeError("basic_feature_decoder (MLP) returned None.")
        grid_rec = self.grid_decoder(x_fused_rec)
        grid_rec_final = grid_rec
        feat_rec_aabb = None
        if self.reconstruct_aabb:
            feat_rec_aabb = self.aabb_decoder(x_fused_rec)
            
        if grid_rec_final is not None and self.reconstruct_grid and grid_rec_final.ndim == 2:
            grid_rec_final = grid_rec_final.view(
                -1, self.grid_shape[0], self.grid_shape[1], self.grid_shape[2]
            )


        loss_feat, loss_grid, loss_aabb = torch.tensor(0.0, device=encoder_rep.device), \
                                          torch.tensor(0.0, device=encoder_rep.device), \
                                          torch.tensor(0.0, device=encoder_rep.device)
        grid_loss_dict = {}

        if targets is not None:
            for key, value in targets.items():
                if isinstance(value, torch.Tensor):
                    targets[key] = value.to(encoder_rep.device)

            target_features_raw = targets["features"]
            target_grid_uv = targets["grid"]
            target_aabb_raw = targets.get("aabb_params")


            if feat_rec_basic is not None:
                target_basic_for_loss = target_features_raw
                pred_basic_for_loss = feat_rec_basic
                if self.use_virtual_node and self.mask_rate == 0:
                    real_nodes_idx = torch.where(~g.ndata['is_virtual'])[0]
                    pred_basic_for_loss = feat_rec_basic[real_nodes_idx]
                elif self.mask_rate > 0 and mask_nodes.numel() > 0:
                    target_basic_for_loss = target_features_raw[mask_nodes]
                    pred_basic_for_loss = feat_rec_basic[mask_nodes]
                elif self.mask_rate > 0 and mask_nodes.numel() == 0:
                    loss_feat = torch.tensor(0.0, device=encoder_rep.device)
                
                if pred_basic_for_loss.shape[0] > 0:
                    loss_feat = self.feat_loss_fn(pred_basic_for_loss, target_basic_for_loss)

            if self.reconstruct_aabb and feat_rec_aabb is not None and target_aabb_raw is not None:
                target_aabb_for_loss = target_aabb_raw
                pred_aabb_for_loss = feat_rec_aabb
                if self.use_virtual_node and self.mask_rate == 0:
                    real_nodes_idx = torch.where(~g.ndata['is_virtual'])[0]
                    pred_aabb_for_loss = feat_rec_aabb[real_nodes_idx]
                elif self.mask_rate > 0 and mask_nodes.numel() > 0:
                    target_aabb_for_loss = target_aabb_raw[mask_nodes]
                    pred_aabb_for_loss = feat_rec_aabb[mask_nodes]
                elif self.mask_rate > 0 and mask_nodes.numel() == 0:
                        loss_aabb = torch.tensor(0.0, device=encoder_rep.device)
                
                if pred_aabb_for_loss.shape[0] > 0:
                    loss_aabb = self.aabb_loss_fn(pred_aabb_for_loss, target_aabb_for_loss)

            if self.reconstruct_grid and grid_rec_final is not None:
                target_grid_for_loss = target_grid_uv
                pred_grid_for_loss = grid_rec_final
                if self.use_virtual_node and self.mask_rate == 0:
                    real_nodes_idx = torch.where(~g.ndata['is_virtual'])[0]
                    pred_grid_for_loss = grid_rec_final[real_nodes_idx]
                elif self.mask_rate > 0 and mask_nodes.numel() > 0:
                    target_grid_for_loss = target_grid_uv[mask_nodes]
                    pred_grid_for_loss = grid_rec_final[mask_nodes]
                elif self.mask_rate > 0 and mask_nodes.numel() == 0:
                    loss_grid = torch.tensor(0.0, device=encoder_rep.device)
                    grid_loss_dict = {}
                
                if pred_grid_for_loss.shape[0] > 0:

                    if pred_grid_for_loss.ndim == 4 and pred_grid_for_loss.shape[0] > 0 :
                        loss_grid_tuple_val = self.grid_loss_fn(pred_grid_for_loss, target_grid_for_loss)
                        loss_grid, grid_loss_dict = loss_grid_tuple_val[0], loss_grid_tuple_val[1]

        loss_components = {
            "loss_feat_basic": loss_feat.detach().item(),
            "loss_grid_uv": loss_grid.detach().item(), 
            "loss_intermediate_fused": loss_intermediate.detach().item(), 
            "loss_aabb_params": loss_aabb.detach().item(), 
        }
        
        if grid_loss_dict: 
            loss_components.update({
                f"grid_{k}": v for k, v in grid_loss_dict.items()
            })
        final_reconstruction_loss = (self.feat_weight * loss_feat) + (self.grid_weight * loss_grid) + (self.aabb_weight * loss_aabb)
        total_loss = (self.intermediate_loss_weight * loss_intermediate) + \
                     (self.final_rec_loss_weight * final_reconstruction_loss)
        
        loss_components["weighted_loss_feat_basic"] = (self.final_rec_loss_weight * self.feat_weight * loss_feat).detach().item()
        loss_components["weighted_loss_grid_uv"] = (self.final_rec_loss_weight * self.grid_weight * loss_grid).detach().item()
        loss_components["weighted_loss_aabb_params"] = (self.final_rec_loss_weight * self.aabb_weight * loss_aabb).detach().item() 
        if self.intermediate_loss_weight > 0: 
             loss_components["weighted_loss_intermediate_fused"] = (self.intermediate_loss_weight * loss_intermediate).detach().item()
        
        return total_loss, loss_components, feat_rec_basic, grid_rec_final, enc_out_edge_feat, mask_nodes

    def encoding_mask_noise(self, g, x, mask_rate=0.3):
        if self.use_virtual_node:
            real_nodes_idx = torch.where(~g.ndata['is_virtual'])[0]
            num_nodes = len(real_nodes_idx)
            perm = torch.randperm(num_nodes, device=x.device)
            num_mask_nodes = int(mask_rate * num_nodes)
            
            mask_nodes_perm_idx = perm[:num_mask_nodes]
            mask_nodes = real_nodes_idx[mask_nodes_perm_idx]
            keep_nodes_perm_idx = perm[num_mask_nodes:]
            keep_nodes = real_nodes_idx[keep_nodes_perm_idx]
        else:
            num_nodes = g.num_nodes()
            perm = torch.randperm(num_nodes, device=x.device)
            num_mask_nodes = int(mask_rate * num_nodes)
            mask_nodes = perm[:num_mask_nodes]
            keep_nodes = perm[num_mask_nodes:]

        out_x = x.clone()
        token_nodes = mask_nodes
        out_x[mask_nodes] = 0.0

        if self.enc_mask_token.device != out_x.device:
            self.enc_mask_token = self.enc_mask_token.to(out_x.device)
        if self.enc_mask_token.dtype != out_x.dtype:
            self.enc_mask_token = self.enc_mask_token.to(out_x.dtype)

        out_x[token_nodes] = self.enc_mask_token
        
        use_g = g.clone()

        return use_g, out_x, (mask_nodes, keep_nodes, token_nodes)
