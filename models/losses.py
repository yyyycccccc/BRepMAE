import math
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch3d.loss import chamfer_distance


def auc_pair_loss(x, y, z):
    x = F.normalize(x, dim=-1, p=2)
    y = F.normalize(y, dim=-1, p=2)
    z = F.normalize(z, dim=-1, p=2)
    sim_pos = torch.einsum("ne,me->nm", x, y)
    sim_neg = torch.einsum("ne,qe->nq", x, z)
    return -torch.log(torch.sigmoid(sim_pos)).mean() - torch.log(1 - torch.sigmoid(sim_neg)).mean()


def sce_loss(x, y, alpha=3):
    x = F.normalize(x, p=2, dim=-1)
    y = F.normalize(y, p=2, dim=-1)
    return (1 - (x * y).sum(dim=-1)).pow_(alpha).mean()


def cosine_similarity_loss(x, y, eps=1e-8):
    x_norm = F.normalize(x, p=2, dim=-1)
    y_norm = F.normalize(y, p=2, dim=-1)
    cosine = (x_norm * y_norm).sum(dim=-1)
    return (1.0 - cosine).mean()


def chamfer_distance_safe(x, y, batch_reduction='mean', point_reduction='mean'):
    assert x.device == y.device, "Input tensors must be on the same device"
    loss, _ = chamfer_distance(x, y, batch_reduction=batch_reduction, point_reduction=point_reduction)
    return loss


class UVGridLoss(nn.Module):
    """Mixed reconstruction loss for UV-grid features."""

    def __init__(
        self,
        coord_weight,
        normal_weight,
        mask_weight,
        use_sce_for_normal=True,
        alpha_normal=2.0,
        mask_channel_idx=-1,
        use_mse_for_coords=False,
        use_mse_for_normal=False,
    ):
        super(UVGridLoss, self).__init__()
        self.coord_weight = coord_weight
        self.normal_weight = normal_weight
        self.mask_weight = mask_weight
        self.use_sce_for_normal = use_sce_for_normal
        self.alpha_normal = alpha_normal
        self.mask_channel_idx = mask_channel_idx
        self.use_mse_for_coords = use_mse_for_coords
        self.use_mse_for_normal = use_mse_for_normal
        self.coord_loss_fn = nn.MSELoss()

        if self.use_mse_for_normal:
            self.normal_loss_fn = nn.MSELoss()
        elif self.use_sce_for_normal:
            self.normal_loss_fn = partial(sce_loss, alpha=self.alpha_normal)
        else:
            self.normal_loss_fn = cosine_similarity_loss

        self.mask_loss_fn = nn.BCEWithLogitsLoss()

    def forward(self, pred, target):
        if hasattr(pred, 'is_sparse') and pred.is_sparse:
            pred = pred.to_dense()

        if pred.ndim == 2 and target.ndim == 4:
            num_nodes_masked = pred.shape[0]
            c_t, h_t, w_t = target.shape[1], target.shape[2], target.shape[3]
            if pred.shape[1] != c_t * h_t * w_t:
                raise ValueError(f"Cannot reshape UV-grid prediction {pred.shape} to target shape {target.shape}.")
            pred = pred.view(num_nodes_masked, c_t, h_t, w_t)

        batch_size = pred.shape[0]
        if pred.ndim != 4:
            raise ValueError(
                f"UVGridLoss expects a 4D prediction tensor, got {pred.shape}. Target shape: {target.shape}"
            )

        _, _, height, width = pred.shape
        num_points = height * width
        coords_pred = pred[:, :3, :, :]
        coords_target = target[:, :3, :, :]

        if self.use_mse_for_coords:
            coord_loss_raw = F.mse_loss(coords_pred, coords_target)
        else:
            pc_pred = coords_pred.permute(0, 2, 3, 1).reshape(batch_size, num_points, 3)
            pc_target = coords_target.permute(0, 2, 3, 1).reshape(batch_size, num_points, 3)
            coord_loss_raw = chamfer_distance_safe(pc_pred, pc_target)

        normals_pred = pred[:, 3:6, :, :]
        normals_target = target[:, 3:6, :, :]
        normals_pred_flat = normals_pred.permute(0, 2, 3, 1).reshape(-1, 3)
        normals_target_flat = normals_target.permute(0, 2, 3, 1).reshape(-1, 3)
        normal_loss = self.normal_loss_fn(normals_pred_flat, normals_target_flat)

        mask_pred = pred[:, self.mask_channel_idx, :, :]
        mask_target = target[:, self.mask_channel_idx, :, :]
        mask_loss = self.mask_loss_fn(mask_pred.reshape(-1), mask_target.reshape(-1))

        total_loss = (
            self.coord_weight * coord_loss_raw
            + self.normal_weight * normal_loss
            + self.mask_weight * mask_loss
        )

        loss_components = {
            "coord_loss": coord_loss_raw.detach().item(),
            "normal_loss": normal_loss.detach().item(),
            "mask_loss": mask_loss.detach().item(),
            "weighted_coord_loss": (self.coord_weight * coord_loss_raw).detach().item(),
            "weighted_normal_loss": (self.normal_weight * normal_loss).detach().item(),
            "weighted_mask_loss": (self.mask_weight * mask_loss).detach().item(),
        }
        return total_loss, loss_components


def _no_grad_trunc_normal_(tensor, mean, std, a, b):
    def norm_cdf(x):
        return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0

    with torch.no_grad():
        l = norm_cdf((a - mean) / std)
        u = norm_cdf((b - mean) / std)
        tensor.uniform_(2 * l - 1, 2 * u - 1)
        tensor.erfinv_()
        tensor.mul_(std * math.sqrt(2.0))
        tensor.add_(mean)
        tensor.clamp_(min=a, max=b)
        return tensor


def trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0):
    return _no_grad_trunc_normal_(tensor, mean, std, a, b)
