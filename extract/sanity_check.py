"""Sanity-check acts.npy and make the PCA-to-RGB figure.

Usage:
    python extract/sanity_check.py --data /scratch/nmep-sae/data --out viz/pca_rgb.png

Prints shape / dtype / NaN count / mean / std / token-norm stats, then fits a 3-component
PCA on patch tokens from many images and colors each image's 16x16 patch grid by those 3
components. If extraction is right, objects (bed, table, wall, floor) show up as coherent
color blobs that line up with the photo. Pure noise or stripes = something is wrong.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--acts-name", default="acts.npy")
    p.add_argument("--out", default="pca_rgb.png")
    p.add_argument("--show", type=int, nargs="*", default=[0, 1, 2, 3, 4, 5],
                   help="image indices to plot")
    p.add_argument("--fit-images", type=int, default=300, help="images used to fit PCA")
    args = p.parse_args()

    acts = np.load(os.path.join(args.data, args.acts_name), mmap_mode="r")
    images = np.load(os.path.join(args.data, "images.npy"), mmap_mode="r")
    print("acts:", acts.shape, acts.dtype, "| images:", images.shape, images.dtype)
    assert acts.shape[0] == images.shape[0], "acts and images have different N!"
    assert acts.shape[1] == 256, "expected 256 patch tokens (did you drop CLS + 4 registers?)"

    a = np.asarray(acts, dtype=np.float32)
    n_nan, n_inf = int(np.isnan(a).sum()), int(np.isinf(a).sum())
    print(f"NaN: {n_nan}  Inf: {n_inf}")
    print(f"mean {a.mean():.4f}  std {a.std():.4f}  min {a.min():.2f}  max {a.max():.2f}")
    norms = np.linalg.norm(a, axis=-1)  # [N, 256]
    print(f"token L2 norm: median {np.median(norms):.2f}  p99 {np.percentile(norms, 99):.2f}"
          f"  max {norms.max():.2f}")
    if norms.max() > 10 * np.median(norms):
        print("WARNING: some tokens have >10x median norm. Did a register/CLS token sneak in?")

    split_path = os.path.join(args.data, "split.json")
    if os.path.exists(split_path):
        split = json.load(open(split_path))
        overlap = set(split["train"]) & set(split["analysis"])
        print(f"split: {len(split['train'])} train / {len(split['analysis'])} analysis,"
              f" overlap {len(overlap)}")

    # PCA on patch tokens from a subset of images
    rng = np.random.default_rng(0)
    fit_idx = rng.choice(a.shape[0], size=min(args.fit_images, a.shape[0]), replace=False)
    X = a[fit_idx].reshape(-1, a.shape[-1])
    mu = X.mean(0)
    _, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    comps = Vt[:3]
    var = (S ** 2) / (S ** 2).sum()
    print("PCA explained variance (top 3):", np.round(var[:3], 3))

    proj_all = (X - mu) @ comps.T
    lo, hi = np.percentile(proj_all, 1, axis=0), np.percentile(proj_all, 99, axis=0)

    show = [i for i in args.show if i < a.shape[0]]
    fig, axes = plt.subplots(2, len(show), figsize=(2.6 * len(show), 5.4))
    axes = np.array(axes).reshape(2, -1)
    for col, i in enumerate(show):
        proj = (a[i] - mu) @ comps.T                       # [256, 3]
        rgb = np.clip((proj - lo) / (hi - lo + 1e-8), 0, 1).reshape(16, 16, 3)
        rgb_big = np.asarray(Image.fromarray((rgb * 255).astype(np.uint8))
                             .resize((224, 224), Image.NEAREST))
        axes[0, col].imshow(images[i]); axes[0, col].set_title(f"img {i}", fontsize=9)
        axes[1, col].imshow(rgb_big)
        for r in range(2):
            axes[r, col].axis("off")
    fig.suptitle("DINOv2 patch features, top-3 PCA components as RGB")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print("saved", args.out)

    ok = n_nan == 0 and n_inf == 0 and a.shape[1:] == (256, 384)
    print("SANITY CHECK", "PASSED" if ok else "FAILED")


if __name__ == "__main__":
    main()
