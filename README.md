# DINOv2 Sparse Autoencoder (NMEP Fall 2026 Final Project)

TopK sparse autoencoder on frozen DINOv2 ViT-S/14 (with registers) patch tokens, trained on
NYU Depth v2. Team: Luise Haller, Kavya Gupta, Ananya Pradhan, Saanvi Sheoran.

```
extract/   NYU preprocessing + DINOv2 feature extraction (Luise)
sae/       TopK SAE training (Saanvi)
viz/       feature galleries, top-activating patches (Kavya)
```

## Data format (read this before writing code)

All data lives on Honeydew in **`/scratch/nmep-sae/data/`** (never commit `.npy` files).

| File | dtype | Shape | What it is |
|---|---|---|---|
| `acts.npy` | float16 | `[1449, 256, 384]` | DINOv2 patch tokens from `hidden_states[10]`, CLS + 4 registers dropped |
| `images.npy` | uint8 | `[1449, 224, 224, 3]` | RGB crops (0..255, **not** normalized), the exact pixels DINOv2 saw |
| `depths.npy` | float16 | `[1449, 224, 224]` | Ground-truth depth in meters, cropped like the images (for Q2 if we get there) |
| `split.json` | json | | `{"train": [1200 indices], "analysis": [249 indices], "seed": 0}` |
| `acts_meta.json` | json | | model id, layer, shapes |

**Patch ↔ pixel mapping.** The 256 tokens are a 16×16 grid in row-major order. Token `t` is
row `r = t // 16`, column `c = t % 16`, and covers pixels
`images[i, 14*r : 14*r+14, 14*c : 14*c+14]`.

**Loading for SAE training** (flatten to one row per patch):

```python
import json, numpy as np, torch
D = "/scratch/nmep-sae/data"
acts  = np.load(f"{D}/acts.npy", mmap_mode="r")            # [1449, 256, 384] float16
split = json.load(open(f"{D}/split.json"))
X = torch.from_numpy(acts[split["train"]].astype(np.float32)).reshape(-1, 384)  # [307200, 384]
# global index of row j:  image = split["train"][j // 256], patch = j % 256
```

## No real data yet? Use dummy data

Same files, same shapes, random but structured values:

```bash
python extract/make_dummy_data.py --out dummy_data --n 100   # small and fast
python extract/make_dummy_data.py --out dummy_data           # full size, ~650 MB
```

Then point your code at `dummy_data/` instead of `/scratch/nmep-sae/data/`.

## Reproduce the data

```bash
pip install -r requirements.txt
wget -c http://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat -P /scratch/nmep-sae/data
python extract/prepare_nyu.py --mat /scratch/nmep-sae/data/nyu_depth_v2_labeled.mat --out /scratch/nmep-sae/data
python extract/extract.py     --data /scratch/nmep-sae/data --layer 10
python extract/sanity_check.py --data /scratch/nmep-sae/data --out viz/pca_rgb.png
```
