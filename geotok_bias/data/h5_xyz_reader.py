import glob
from typing import Dict, Tuple

import h5py
import numpy as np


class H5XYZReader:
    """Lazy HDF5 reader for VGGT xyz/conf shards."""

    def __init__(self, h5_glob: str, item_group: str = "items"):
        self.h5_glob = h5_glob
        self.item_group = item_group
        self.paths = sorted(glob.glob(h5_glob))
        if not self.paths:
            raise FileNotFoundError(f"No H5 files matched: {h5_glob}")

        self.index: Dict[int, Tuple[str, str]] = {}
        self._handles: Dict[str, h5py.File] = {}
        self._build_index()
        print(f"[H5XYZReader] indexed {len(self.index)} items from {len(self.paths)} shards")

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_handles"] = {}
        return state

    def _build_index(self) -> None:
        for path in self.paths:
            with h5py.File(path, "r") as f:
                if self.item_group not in f:
                    raise KeyError(f"{path} has no group named '{self.item_group}'")
                items = f[self.item_group]
                for key in items.keys():
                    if key.startswith("_tmp_"):
                        continue
                    try:
                        idx = int(key)
                    except ValueError:
                        continue
                    self.index[idx] = (path, key)

    def _get_handle(self, path: str) -> h5py.File:
        if path not in self._handles:
            try:
                self._handles[path] = h5py.File(path, "r", swmr=True)
            except ValueError:
                self._handles[path] = h5py.File(path, "r")
        return self._handles[path]

    def read(self, row_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        row_idx = int(row_idx)
        if row_idx not in self.index:
            raise KeyError(f"row_idx={row_idx} not found in xyz H5 shards")

        path, key = self.index[row_idx]
        f = self._get_handle(path)
        group = f[self.item_group][key]

        if "xyz" not in group or "conf" not in group:
            raise KeyError(f"{path}:{self.item_group}/{key} must contain xyz and conf")

        xyz = group["xyz"][:].astype("float32", copy=False)
        conf = group["conf"][:].astype("float32", copy=False)
        if xyz.ndim != 3 or xyz.shape[-1] != 3:
            raise ValueError(f"xyz for row_idx={row_idx} must be [H,W,3], got {xyz.shape}")
        if conf.ndim != 2:
            raise ValueError(f"conf for row_idx={row_idx} must be [H,W], got {conf.shape}")
        return xyz, conf

    def close(self) -> None:
        for handle in self._handles.values():
            handle.close()
        self._handles = {}
