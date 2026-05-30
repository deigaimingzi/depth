import torch


def build_xy_dist(h: int, w: int, device, dtype) -> torch.Tensor:
    yy, xx = torch.meshgrid(
        torch.arange(h, device=device),
        torch.arange(w, device=device),
        indexing="ij",
    )
    coords = torch.stack([yy, xx], dim=-1).reshape(-1, 2).float()
    dist = (coords[:, None, :] - coords[None, :, :]).abs().sum(dim=-1)
    dist = dist / max(float(h + w), 1.0)
    return dist.to(dtype)
