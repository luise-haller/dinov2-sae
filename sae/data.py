"""Load saved DINOv2 patch features for SAE training.

Accepts .npy, .pt or .h5/.hdf5 holding either
  [n_images, n_tokens, d]  (preferred: keeps which image each patch came from), or
  [n_tokens_total, d]      (already flattened).

Row order after flattening is image-major: row = image_idx * n_patches + patch_idx,
so top-activating rows can be mapped back to (image, patch) for visualization.
"""

import math

import numpy as np
import torch


def load_array(path: str, h5_key: str | None = None) -> np.ndarray:
    if path.endswith(".npy"):
        return np.load(path, mmap_mode="r")
    if path.endswith(".pt"):
        obj = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(obj, dict):
            if h5_key is None:
                raise ValueError(f"{path} holds a dict with keys {list(obj)}; pass --key")
            obj = obj[h5_key]
        return obj.numpy() if torch.is_tensor(obj) else np.asarray(obj)
    if path.endswith((".h5", ".hdf5")):
        import h5py
        with h5py.File(path, "r") as f:
            keys = list(f.keys())
            key = h5_key or (keys[0] if len(keys) == 1 else None)
            if key is None:
                raise ValueError(f"{path} has datasets {keys}; pass --key")
            return f[key][:]
    raise ValueError(f"Unsupported file type: {path}")


def load_patch_tokens(path: str, h5_key: str | None = None, drop_prefix: int = 0):
    """Returns (tokens [N, d] float32 tensor, grid info dict or None)."""
    arr = load_array(path, h5_key)
    if arr.ndim == 3:
        n_img, n_tok, d = arr.shape
        arr = arr[:, drop_prefix:, :]
        n_patch = n_tok - drop_prefix
        side = math.isqrt(n_patch)
        if side * side != n_patch:
            raise ValueError(
                f"{n_tok} tokens per image minus drop_prefix={drop_prefix} leaves {n_patch}, "
                f"which isn't a square patch grid. DINOv2-with-registers outputs 1 CLS + 4 "
                f"register tokens first, so you probably want --drop-prefix 5.")
        grid = {"n_images": n_img, "n_patches": n_patch, "grid": side}
        tokens = arr.reshape(-1, d)
    elif arr.ndim == 2:
        if drop_prefix:
            raise ValueError("--drop-prefix only works on [n_images, n_tokens, d] arrays")
        tokens, grid = arr, None
    else:
        raise ValueError(f"Expected 2D or 3D features, got shape {arr.shape}")
    return torch.from_numpy(np.ascontiguousarray(tokens, dtype=np.float32)), grid


def split_from_json(tokens: torch.Tensor, grid: dict | None, split_path: str,
                    train_key: str = "train", val_key: str = "analysis"):
    """Use the team's fixed image split (split.json: {"train": [...], "analysis": [...]})."""
    import json
    if grid is None:
        raise ValueError("--split-json needs per-image features shaped [n_images, n_patches, d]")
    with open(split_path) as f:
        split = json.load(f)
    by_img = tokens.view(grid["n_images"], grid["n_patches"], -1)
    d = tokens.shape[1]
    train = by_img[torch.tensor(split[train_key])].reshape(-1, d)
    val = by_img[torch.tensor(split[val_key])].reshape(-1, d) if val_key in split else tokens[:0]
    return train, val


def split_by_image(tokens: torch.Tensor, grid: dict | None, val_frac: float, seed: int):
    """Hold out whole images for validation (avoids leaking neighbouring patches)."""
    g = torch.Generator().manual_seed(seed)
    if grid is None:
        perm = torch.randperm(len(tokens), generator=g)
        n_val = int(len(tokens) * val_frac)
        return tokens[perm[n_val:]], tokens[perm[:n_val]]
    n_img, P = grid["n_images"], grid["n_patches"]
    perm = torch.randperm(n_img, generator=g)
    n_val = max(1, int(n_img * val_frac)) if val_frac > 0 else 0
    val_imgs, train_imgs = perm[:n_val], perm[n_val:]
    by_img = tokens.view(n_img, P, -1)
    return by_img[train_imgs].reshape(-1, tokens.shape[1]), by_img[val_imgs].reshape(-1, tokens.shape[1])
