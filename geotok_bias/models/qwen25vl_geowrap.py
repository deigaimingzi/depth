import os
from typing import Any

import torch
import torch.nn as nn

from geotok_bias.models.qgeo_xyz_adapter import QGeoXYZAdapter

QGEO_ADAPTER_FILENAME = "qgeo_adapter.pt"


class GeoVisualWrapper(nn.Module):
    """Wrap Qwen2.5-VL visual encoder and refine visual tokens with Q-Geo."""

    def __init__(
        self,
        visual: nn.Module,
        hidden_size: int,
        spatial_merge_size: int,
        num_heads: int = 8,
        mlp_ratio: float = 2.0,
        num_layers: int = 1,
        init_lambda: float = 0.0,
        use_conf_bias: bool = True,
    ):
        super().__init__()
        self.visual = visual
        self.hidden_size = hidden_size
        self.spatial_merge_size = spatial_merge_size
        self.qgeo_adapter = QGeoXYZAdapter(
            dim=hidden_size,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            num_layers=num_layers,
            init_lambda=init_lambda,
            use_conf_bias=use_conf_bias,
        )

        self._xyz_tokens: torch.Tensor | None = None
        self._conf_tokens: torch.Tensor | None = None
        self._valid_mask: torch.Tensor | None = None

    def set_geometry(
        self,
        xyz_tokens: torch.Tensor,
        conf_tokens: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> None:
        self._xyz_tokens = xyz_tokens
        self._conf_tokens = conf_tokens
        self._valid_mask = valid_mask

    def clear_geometry(self) -> None:
        self._xyz_tokens = None
        self._conf_tokens = None
        self._valid_mask = None

    def _adapter_to_embed_device(self, embeds: torch.Tensor) -> None:
        param = next(self.qgeo_adapter.parameters())
        if param.device != embeds.device or param.dtype != embeds.dtype:
            self.qgeo_adapter.to(device=embeds.device, dtype=embeds.dtype)

    @staticmethod
    def _match_length(tensor: torch.Tensor, target_len: int, trailing_shape: tuple[int, ...]) -> torch.Tensor:
        if tensor.shape[1] == target_len:
            return tensor
        if tensor.shape[1] > target_len:
            return tensor[:, :target_len]
        pad_shape = (tensor.shape[0], target_len - tensor.shape[1], *trailing_shape)
        pad = tensor.new_zeros(pad_shape)
        return torch.cat([tensor, pad], dim=1)

    def _extract_embeds(self, out: Any) -> tuple[torch.Tensor, Any | None]:
        if torch.is_tensor(out):
            return out, None
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            return out.pooler_output, out
        if isinstance(out, (tuple, list)) and out and torch.is_tensor(out[0]):
            return out[0], None
        raise TypeError(f"Unsupported visual output type: {type(out)}")

    def forward(self, hidden_states, grid_thw, **kwargs):
        out = self.visual(hidden_states, grid_thw=grid_thw, **kwargs)
        embeds, output_obj = self._extract_embeds(out)

        if self._xyz_tokens is None:
            return out
        if embeds.dim() != 2:
            raise ValueError(f"Expected Qwen visual embeds [sum_L,C], got {tuple(embeds.shape)}")

        self._adapter_to_embed_device(embeds)

        chunks = []
        lengths = []
        grid_hw = []
        cursor = 0
        for grid in grid_thw:
            t, gh, gw = [int(x) for x in grid.tolist()]
            if t != 1:
                raise ValueError(f"single-image training expects image_grid_thw T=1, got {t}")
            h = gh // self.spatial_merge_size
            w = gw // self.spatial_merge_size
            length = h * w
            chunks.append(embeds[cursor : cursor + length])
            lengths.append(length)
            grid_hw.append((h, w))
            cursor += length

        if cursor != embeds.shape[0]:
            raise ValueError(f"visual token count mismatch: consumed {cursor}, embeds has {embeds.shape[0]}")

        batch_size = len(chunks)
        max_len = max(lengths)
        channels = embeds.shape[-1]
        x = embeds.new_zeros(batch_size, max_len, channels)
        valid = torch.zeros(batch_size, max_len, dtype=torch.bool, device=embeds.device)
        for idx, chunk in enumerate(chunks):
            x[idx, : chunk.shape[0]] = chunk
            valid[idx, : chunk.shape[0]] = True

        xyz = self._xyz_tokens.to(device=embeds.device, dtype=torch.float32)
        conf = self._conf_tokens.to(device=embeds.device, dtype=torch.float32)
        xyz = self._match_length(xyz, max_len, (3,))
        conf = self._match_length(conf, max_len, ())

        if self._valid_mask is not None:
            geo_valid = self._valid_mask.to(device=embeds.device, dtype=torch.bool)
            geo_valid = self._match_length(geo_valid, max_len, ())
            geo_valid = geo_valid & valid
        else:
            geo_valid = valid

        refined = self.qgeo_adapter(
            x=x,
            xyz=xyz,
            conf=conf,
            grid_hw=grid_hw,
            valid_mask=geo_valid,
        )

        refined_flat = torch.cat([refined[idx, :length] for idx, length in enumerate(lengths)], dim=0)
        if output_obj is not None and hasattr(output_obj, "pooler_output"):
            output_obj.pooler_output = refined_flat
            return output_obj
        return refined_flat


def _get_config(model) -> Any:
    if hasattr(model, "config"):
        return model.config
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        return getattr(model.base_model.model, "config", None)
    return None


def _hidden_size_from_config(config: Any) -> int:
    if config is None:
        raise AttributeError("Cannot infer hidden size without model.config")
    if hasattr(config, "text_config") and hasattr(config.text_config, "hidden_size"):
        return int(config.text_config.hidden_size)
    if hasattr(config, "hidden_size"):
        return int(config.hidden_size)
    raise AttributeError("Cannot infer Qwen text hidden size from config")


def _vision_config_from_config(config: Any) -> Any:
    if config is not None and hasattr(config, "vision_config"):
        return config.vision_config
    return None


def get_geo_visual_wrapper(model: nn.Module) -> GeoVisualWrapper:
    for module in model.modules():
        if isinstance(module, GeoVisualWrapper):
            return module
    raise AttributeError("Cannot find installed GeoVisualWrapper")


def install_geo_visual_wrapper(
    model: nn.Module,
    num_heads: int = 8,
    mlp_ratio: float = 2.0,
    num_layers: int = 1,
    init_lambda: float = 0.0,
    use_conf_bias: bool = True,
) -> GeoVisualWrapper:
    try:
        return get_geo_visual_wrapper(model)
    except AttributeError:
        pass

    config = _get_config(model)
    vision_config = _vision_config_from_config(config)
    hidden_size = _hidden_size_from_config(config)
    spatial_merge_size = getattr(vision_config, "spatial_merge_size", 2)

    candidates = []
    if hasattr(model, "model") and hasattr(model.model, "visual"):
        candidates.append((model.model, "visual"))
    if hasattr(model, "visual"):
        candidates.append((model, "visual"))
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        base = model.base_model.model
        if hasattr(base, "model") and hasattr(base.model, "visual"):
            candidates.append((base.model, "visual"))
        if hasattr(base, "visual"):
            candidates.append((base, "visual"))

    for parent, attr in candidates:
        visual = getattr(parent, attr)
        if isinstance(visual, GeoVisualWrapper):
            return visual
        wrapper = GeoVisualWrapper(
            visual=visual,
            hidden_size=hidden_size,
            spatial_merge_size=int(spatial_merge_size),
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            num_layers=num_layers,
            init_lambda=init_lambda,
            use_conf_bias=use_conf_bias,
        )
        setattr(parent, attr, wrapper)
        return wrapper

    raise AttributeError("Cannot find Qwen2.5-VL visual module")


def save_qgeo_adapter(model: nn.Module, output_dir: str) -> str:
    wrapper = get_geo_visual_wrapper(model)
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, QGEO_ADAPTER_FILENAME)
    payload = {
        "state_dict": wrapper.qgeo_adapter.state_dict(),
        "hidden_size": wrapper.hidden_size,
        "spatial_merge_size": wrapper.spatial_merge_size,
    }
    torch.save(payload, path)
    return path


def load_qgeo_adapter(model: nn.Module, checkpoint_dir: str, strict: bool = True) -> bool:
    path = os.path.join(checkpoint_dir, QGEO_ADAPTER_FILENAME)
    if not os.path.exists(path):
        return False
    wrapper = get_geo_visual_wrapper(model)
    payload = torch.load(path, map_location="cpu")
    state_dict = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
    wrapper.qgeo_adapter.load_state_dict(state_dict, strict=strict)
    return True
