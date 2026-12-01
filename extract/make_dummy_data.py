"""Make fake data in the exact real format so teammates can write SAE / viz code today.

Usage:
    python extract/make_dummy_data.py --out dummy_data          # full size (~650 MB)
    python extract/make_dummy_data.py --out dummy_data --n 100  # small, fast

Writes the same files the real pipeline writes:
    images.npy  uint8   [N, 224, 224, 3]
    depths.npy  float16 [N, 224, 224]
    acts.npy    float16 [N, 256, 384]
    split.json  {"train": [...], "analysis": [...], "seed": 0}
    acts_meta.json

The acts are random but not pure noise: each image is a few colored blobs, and each blob
gets its own random 384-d "concept" vector plus noise, so a working SAE should find
something and top-activating-patch code has structure to show.
"""
import argparse
import json
import os

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="dummy_data")
    p.add_argument("--n", type=int, default=1449)
    p.add_argument("--n-train", type=int, default=None, help="default: ~83%% of n (1200/1449)")
    p.add_argument("--n-concepts", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    n, d = args.n, 384

    concepts = rng.normal(size=(args.n_concepts, d)).astype(np.float32) * 2.0
    colors = rng.integers(0, 256, size=(args.n_concepts, 3))

    images = np.lib.format.open_memmap(os.path.join(args.out, "images.npy"), mode="w+",
                                       dtype=np.uint8, shape=(n, 224, 224, 3))
    depths = np.lib.format.open_memmap(os.path.join(args.out, "depths.npy"), mode="w+",
                                       dtype=np.float16, shape=(n, 224, 224))
    acts = np.lib.format.open_memmap(os.path.join(args.out, "acts.npy"), mode="w+",
                                     dtype=np.float16, shape=(n, 256, d))

    yy, xx = np.mgrid[0:16, 0:16]
    for i in range(n):
        k = rng.integers(2, 5)
        cids = rng.choice(args.n_concepts, size=k, replace=False)
        centers = rng.uniform(0, 16, size=(k, 2))
        dist = ((yy[None] - centers[:, 0, None, None]) ** 2
                + (xx[None] - centers[:, 1, None, None]) ** 2)        # [k,16,16]
        label = dist.argmin(0)                                          # [16,16]
        grid_ids = cids[label]                                          # concept id per patch
        img16 = colors[grid_ids].astype(np.uint8)
        images[i] = np.kron(img16, np.ones((14, 14, 1), dtype=np.uint8))
        a = concepts[grid_ids.reshape(-1)] + rng.normal(size=(256, d)).astype(np.float32)
        acts[i] = a.astype(np.float16)
        dep16 = 1.0 + 4.0 * (yy / 15.0)[::-1] + 0.5 * label             # floor-ish gradient
        depths[i] = np.kron(dep16, np.ones((14, 14))).astype(np.float16)
    images.flush(); depths.flush(); acts.flush()

    n_train = args.n_train if args.n_train is not None else round(n * 1200 / 1449)
    perm = rng.permutation(n).tolist()
    with open(os.path.join(args.out, "split.json"), "w") as f:
        json.dump({"train": sorted(perm[:n_train]), "analysis": sorted(perm[n_train:]),
                   "seed": args.seed}, f)
    with open(os.path.join(args.out, "acts_meta.json"), "w") as f:
        json.dump({"model": "DUMMY (random)", "layer": None, "shape": [n, 256, d],
                   "dtype": "float16", "patch_grid": [16, 16], "patch_order": "row-major"},
                  f, indent=2)
    print(f"wrote dummy data to {args.out}: images {images.shape}, depths {depths.shape},"
          f" acts {acts.shape}, split {n_train}/{n - n_train}")


if __name__ == "__main__":
    main()
