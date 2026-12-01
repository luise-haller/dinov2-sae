"""Run frozen DINOv2 ViT-S/14 (with registers) on images.npy and save patch-token activations.

Usage:
    python extract/extract.py --data /scratch/nmep-sae/data --layer 10

Reads  <data>/images.npy  uint8 [N, 224, 224, 3]
Writes <data>/acts.npy    float16 [N, 256, 384]   (patch tokens only, row-major 16x16 grid)
       <data>/acts_meta.json  (model, layer, shapes, so nobody has to guess later)

Token layout of hidden_states[k] for this model: [CLS, reg1..reg4, 256 patches] = 261 tokens.
hidden_states[0] is the embedding output, hidden_states[k] is the output of block k (1..12).
We drop the first 5 tokens (CLS + 4 registers) to keep the 256 patch tokens.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from transformers import AutoModel

MODEL_ID = "facebook/dinov2-with-registers-small"
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
N_PREFIX = 5  # CLS + 4 registers


def to_model_input(batch_uint8: np.ndarray) -> torch.Tensor:
    """uint8 [B,H,W,3] in 0..255 -> float [B,3,H,W], scaled to 0..1, ImageNet-normalized."""
    x = torch.from_numpy(batch_uint8).permute(0, 3, 1, 2).float() / 255.0
    return (x - IMAGENET_MEAN) / IMAGENET_STD


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="dir containing images.npy")
    p.add_argument("--layer", type=int, default=10, help="hidden_states index, 1..12")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--out-name", default="acts.npy")
    p.add_argument("--limit", type=int, default=None, help="only first N images (for testing)")
    p.add_argument("--model", default=MODEL_ID, help="HF id or local dir (default: %(default)s)")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, torch.cuda.get_device_name(0) if device == "cuda" else "")

    images = np.load(os.path.join(args.data, "images.npy"), mmap_mode="r")
    if args.limit:
        images = images[: args.limit]
    n = images.shape[0]
    assert images.shape[1:] == (224, 224, 3) and images.dtype == np.uint8, images.shape

    model = AutoModel.from_pretrained(args.model).to(device).eval()
    n_layers = model.config.num_hidden_layers
    assert 1 <= args.layer <= n_layers, f"layer must be in 1..{n_layers}"
    assert model.config.num_register_tokens == 4

    out_path = os.path.join(args.data, args.out_name)
    acts = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float16,
                                     shape=(n, 256, model.config.hidden_size))

    t0 = time.time()
    with torch.no_grad():
        for s in range(0, n, args.batch_size):
            e = min(s + args.batch_size, n)
            x = to_model_input(np.ascontiguousarray(images[s:e])).to(device)
            out = model(pixel_values=x, output_hidden_states=True)
            h = out.hidden_states[args.layer]          # [B, 261, 384]
            assert h.shape[1] == N_PREFIX + 256, h.shape
            patches = h[:, N_PREFIX:, :]                # [B, 256, 384]
            acts[s:e] = patches.float().cpu().numpy().astype(np.float16)
            print(f"  {e}/{n}  ({time.time() - t0:.1f}s)")
    acts.flush()

    meta = {"model": args.model, "layer": args.layer, "hidden_states_index": args.layer,
            "tokens_dropped": "CLS + 4 registers (first 5)", "shape": list(acts.shape),
            "dtype": "float16", "patch_grid": [16, 16], "patch_order": "row-major",
            "normalization": "ImageNet mean/std on 0..1 RGB", "input": "images.npy"}
    with open(os.path.join(args.data, "acts_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("saved", out_path, acts.shape, acts.dtype)


if __name__ == "__main__":
    main()
