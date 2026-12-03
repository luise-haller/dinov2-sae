"""Sanity check the TopK SAE on synthetic data with known ground-truth features.

Builds fake "DINOv2 outputs" shaped [n_images, 5 + 256, 384] where every patch is a sparse
sum of known random directions, trains the SAE on them, and checks that
  (1) reconstruction is good (low FVU), and
  (2) most ground-truth directions are recovered by some decoder row (cosine > 0.9).

    python -m sae.sanity_check
"""

import os
import subprocess
import sys

import numpy as np
import torch

from sae.model import TopKSAE

D, N_TRUE, ACTIVE, N_IMG, PREFIX, PATCHES = 384, 1000, 8, 400, 5, 256


def make_data(path, seed=0):
    rng = np.random.default_rng(seed)
    true = rng.standard_normal((N_TRUE, D)).astype(np.float32)
    true /= np.linalg.norm(true, axis=1, keepdims=True)
    n = N_IMG * PATCHES
    idx = np.stack([rng.choice(N_TRUE, ACTIVE, replace=False) for _ in range(n)])
    mags = rng.exponential(1.0, (n, ACTIVE)).astype(np.float32) + 0.5
    x = np.einsum("na,nad->nd", mags, true[idx]) + 3.0  # +offset like real features
    x += 0.01 * rng.standard_normal(x.shape).astype(np.float32)
    feats = np.empty((N_IMG, PREFIX + PATCHES, D), np.float32)
    feats[:, :PREFIX] = 50 * rng.standard_normal((N_IMG, PREFIX, D))  # junk CLS/register tokens
    feats[:, PREFIX:] = x.reshape(N_IMG, PATCHES, D)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, feats)
    return true


def main():
    data, ckpt = "dummy_data/synthetic_feats.npy", "dummy_data/synthetic_sae.pt"
    true = make_data(data)
    subprocess.run([sys.executable, "-m", "sae.train", "--features", data, "--drop-prefix", "5",
                    "--expansion", "4", "--k", "16", "--epochs", "30", "--batch-size", "2048",
                    "--lr", "1e-3", "--log-every", "200", "--out", ckpt, "--device", "cpu"],
                   check=True)

    model = TopKSAE.load(ckpt)
    cos = torch.from_numpy(true) @ model.W_dec.detach().T
    recovered = (cos.max(1).values > 0.9).float().mean().item()
    fvu = torch.load(ckpt, weights_only=False)["summary"]["val_fvu"]
    print(f"\nval FVU {fvu:.3f}   ground-truth features recovered (cos>0.9): {recovered:.1%}")
    ok = fvu < 0.15 and recovered > 0.8
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
