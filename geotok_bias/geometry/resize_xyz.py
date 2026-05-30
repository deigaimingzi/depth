import torch
import torch.nn.functional as F


def resize_xyz_conf_to_grid(
    xyz_np,
    conf_np,
    h_token: int,
    w_token: int,
    device=None,
    dtype=torch.float32,
):
    """Resize pixel-level xyz/conf arrays to the Qwen visual-token grid."""
    xyz = torch.from_numpy(xyz_np).permute(2, 0, 1).unsqueeze(0).float()
    conf = torch.from_numpy(conf_np).unsqueeze(0).unsqueeze(0).float()

    xyz = F.interpolate(
        xyz,
        size=(h_token, w_token),
        mode="bilinear",
        align_corners=False,
    )[0].permute(1, 2, 0).reshape(-1, 3)

    conf = F.interpolate(
        conf,
        size=(h_token, w_token),
        mode="bilinear",
        align_corners=False,
    )[0, 0].reshape(-1)

    xyz = torch.nan_to_num(xyz, nan=0.0, posinf=0.0, neginf=0.0)
    conf = torch.nan_to_num(conf, nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 1.0)

    if device is not None:
        xyz = xyz.to(device)
        conf = conf.to(device)

    return xyz.to(dtype), conf.to(dtype)


def normalize_xyz_per_image(xyz: torch.Tensor, conf: torch.Tensor | None = None) -> torch.Tensor:
    """Robust per-image normalization for single-image VGGT xyz."""
    valid = torch.isfinite(xyz).all(dim=-1)
    if conf is not None:
        valid = valid & (conf > 0.05)

    if int(valid.sum()) < 8:
        return torch.zeros_like(xyz)

    center = xyz[valid].median(dim=0).values
    xyz = xyz - center

    radius = torch.norm(xyz[valid], dim=-1)
    scale = torch.quantile(radius.float(), 0.9).clamp_min(1e-4)

    xyz = xyz / scale
    return torch.nan_to_num(xyz, nan=0.0, posinf=0.0, neginf=0.0)
