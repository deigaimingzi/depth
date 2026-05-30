import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from geotok_bias.geometry.geometry_bias import build_xy_dist


def _inverse_softplus(value: float) -> float:
    if value <= 0.0:
        return -10.0
    return math.log(math.expm1(value))


def _masked_pair_mean(matrix: torch.Tensor, valid_mask: torch.Tensor | None) -> torch.Tensor:
    if valid_mask is None:
        return matrix.mean(dim=(-1, -2), keepdim=True)
    pair_mask = valid_mask[:, :, None] & valid_mask[:, None, :]
    denom = pair_mask.sum(dim=(-1, -2), keepdim=True).clamp_min(1)
    summed = matrix.masked_fill(~pair_mask, 0.0).sum(dim=(-1, -2), keepdim=True)
    return summed / denom


class QGeoXYZBlock(nn.Module):
    """DFormerv2-style token-token geometry bias block."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        mlp_ratio: float = 2.0,
        init_lambda: float = 0.0,
        use_conf_bias: bool = True,
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.use_conf_bias = use_conf_bias

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

        raw_init = _inverse_softplus(float(init_lambda))
        self.lambda_3d = nn.Parameter(torch.full((num_heads,), raw_init))
        self.lambda_z = nn.Parameter(torch.full((num_heads,), raw_init))
        self.lambda_xy = nn.Parameter(torch.full((num_heads,), raw_init))
        self.lambda_conf = nn.Parameter(torch.zeros(num_heads))

        hidden = int(dim * mlp_ratio)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward_one_group(
        self,
        x: torch.Tensor,
        xyz: torch.Tensor,
        conf: torch.Tensor,
        h: int,
        w: int,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, length, channels = x.shape
        num_heads = self.num_heads
        head_dim = self.head_dim
        dtype = x.dtype
        device = x.device

        residual = x
        x_norm = self.norm1(x)

        qkv = self.qkv(x_norm).view(batch_size, length, 3, num_heads, head_dim)
        q, k, v = qkv.unbind(dim=2)

        q = q.permute(0, 2, 1, 3)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)

        logits = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(head_dim)

        xyz = xyz.to(device=device, dtype=torch.float32)
        conf = conf.to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
        if valid_mask is not None:
            valid_mask = valid_mask.to(device=device, dtype=torch.bool)

        diff = xyz.unsqueeze(2) - xyz.unsqueeze(1)
        dist_3d = torch.norm(diff, dim=-1)
        dist_z = diff[..., 2].abs()

        dist_3d = dist_3d / (_masked_pair_mean(dist_3d, valid_mask) + 1e-6)
        dist_z = dist_z / (_masked_pair_mean(dist_z, valid_mask) + 1e-6)

        xy = build_xy_dist(h, w, device=device, dtype=torch.float32)
        if xy.shape[0] != length:
            xy_full = torch.zeros((length, length), device=device, dtype=torch.float32)
            keep = min(xy.shape[0], length)
            xy_full[:keep, :keep] = xy[:keep, :keep]
            xy = xy_full

        conf_pair = conf.unsqueeze(-1) * conf.unsqueeze(-2)
        conf_bias = torch.log(conf_pair.clamp_min(1e-4))

        lambda_3d = F.softplus(self.lambda_3d).view(1, num_heads, 1, 1)
        lambda_z = F.softplus(self.lambda_z).view(1, num_heads, 1, 1)
        lambda_xy = F.softplus(self.lambda_xy).view(1, num_heads, 1, 1)
        lambda_conf = self.lambda_conf.view(1, num_heads, 1, 1)

        geo_bias = (
            -lambda_3d * dist_3d.unsqueeze(1)
            -lambda_z * dist_z.unsqueeze(1)
            -lambda_xy * xy.unsqueeze(0).unsqueeze(0)
        )
        if self.use_conf_bias:
            geo_bias = geo_bias + lambda_conf * conf_bias.unsqueeze(1)

        logits = logits + geo_bias.to(dtype=logits.dtype)

        if valid_mask is not None:
            key_mask = valid_mask[:, None, None, :]
            logits = logits.masked_fill(~key_mask, torch.finfo(logits.dtype).min)

        attn = torch.softmax(logits.float(), dim=-1).to(v.dtype)
        y = torch.matmul(attn, v)
        y = y.permute(0, 2, 1, 3).reshape(batch_size, length, channels)
        y = self.proj(y)

        x = residual + y
        return x + self.ffn(self.norm2(x))

    def forward(
        self,
        x: torch.Tensor,
        xyz: torch.Tensor,
        conf: torch.Tensor,
        grid_hw: list[tuple[int, int]],
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        outs = []
        for batch_idx, (h, w) in enumerate(grid_hw):
            mask = valid_mask[batch_idx : batch_idx + 1] if valid_mask is not None else None
            outs.append(
                self.forward_one_group(
                    x=x[batch_idx : batch_idx + 1],
                    xyz=xyz[batch_idx : batch_idx + 1],
                    conf=conf[batch_idx : batch_idx + 1],
                    h=h,
                    w=w,
                    valid_mask=mask,
                )
            )
        return torch.cat(outs, dim=0)


class QGeoXYZAdapter(nn.Module):
    """Stack of Q-Geo-XYZ geometry-bias blocks."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        mlp_ratio: float = 2.0,
        num_layers: int = 1,
        init_lambda: float = 0.0,
        use_conf_bias: bool = True,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                QGeoXYZBlock(
                    dim=dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    init_lambda=init_lambda,
                    use_conf_bias=use_conf_bias,
                )
                for _ in range(int(num_layers))
            ]
        )

    def forward(
        self,
        x: torch.Tensor,
        xyz: torch.Tensor,
        conf: torch.Tensor,
        grid_hw: list[tuple[int, int]],
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x=x, xyz=xyz, conf=conf, grid_hw=grid_hw, valid_mask=valid_mask)
        return x
