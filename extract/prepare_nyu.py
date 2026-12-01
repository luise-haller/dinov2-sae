"""Turn NYU Depth v2 (labeled .mat) into 224x224 crops + matching depth + a fixed split.

Usage:
    python extract/prepare_nyu.py --mat /scratch/nmep-sae/data/nyu_depth_v2_labeled.mat \
                                  --out /scratch/nmep-sae/data

Writes to --out:
    images.npy   uint8   [1449, 224, 224, 3]   RGB crops, NOT normalized (good for plotting)
    depths.npy   float16 [1449, 224, 224]      depth in meters, cropped the same way
    split.json   {"train": [...1200 idx], "analysis": [...249 idx], "seed": 0}

Pitfall: the .mat is MATLAB v7.3 (= HDF5), so scipy.io.loadmat fails; use h5py.
MATLAB stores arrays column-major, so h5py shows images as [N, 3, W, H] = [1449, 3, 640, 480]
and depths as [N, W, H] = [1449, 640, 480]. We transpose to [N, H, W, 3] and [N, H, W].
"""
import argparse
import json
import os

import h5py
import numpy as np
from PIL import Image

SIZE = 224


def resize_and_center_crop(img: Image.Image, size: int, resample) -> Image.Image:
    """Resize so the short side == size, then center crop to size x size."""
    w, h = img.size
    scale = size / min(w, h)
    new_w, new_h = round(w * scale), round(h * scale)
    img = img.resize((new_w, new_h), resample=resample)
    left = (new_w - size) // 2
    top = (new_h - size) // 2
    return img.crop((left, top, left + size, top + size))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mat", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n-train", type=int, default=1200)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    with h5py.File(args.mat, "r") as f:
        imgs_ds, deps_ds = f["images"], f["depths"]
        print("raw images:", imgs_ds.shape, imgs_ds.dtype)  # expect (1449, 3, 640, 480) uint8
        print("raw depths:", deps_ds.shape, deps_ds.dtype)  # expect (1449, 640, 480) float32
        n = imgs_ds.shape[0]

        images = np.zeros((n, SIZE, SIZE, 3), dtype=np.uint8)
        depths = np.zeros((n, SIZE, SIZE), dtype=np.float16)
        chunk = 64
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            im = imgs_ds[s:e].transpose(0, 3, 2, 1)  # [B,3,W,H] -> [B,H,W,3] = [B,480,640,3]
            dp = deps_ds[s:e].transpose(0, 2, 1)      # [B,W,H]   -> [B,H,W]   = [B,480,640]
            for i in range(e - s):
                images[s + i] = np.asarray(
                    resize_and_center_crop(Image.fromarray(im[i]), SIZE, Image.BICUBIC))
                # mode "F" = 32-bit float image; bilinear is fine for depth at this resolution
                d = resize_and_center_crop(Image.fromarray(dp[i].astype(np.float32), mode="F"),
                                           SIZE, Image.BILINEAR)
                depths[s + i] = np.asarray(d, dtype=np.float32)
            print(f"  processed {e}/{n}")

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n).tolist()
    split = {"train": sorted(perm[: args.n_train]),
             "analysis": sorted(perm[args.n_train:]),
             "seed": args.seed}

    np.save(os.path.join(args.out, "images.npy"), images)
    np.save(os.path.join(args.out, "depths.npy"), depths)
    with open(os.path.join(args.out, "split.json"), "w") as f:
        json.dump(split, f)

    print("images.npy", images.shape, images.dtype)
    print("depths.npy", depths.shape, depths.dtype,
          f"range {float(depths.min()):.2f}-{float(depths.max()):.2f} m")
    print(f"split: {len(split['train'])} train / {len(split['analysis'])} analysis")


if __name__ == "__main__":
    main()
