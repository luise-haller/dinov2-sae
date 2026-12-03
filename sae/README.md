# TopK SAE

TopK sparse autoencoder (Gao et al., 2024) trained on frozen DINOv2 patch tokens.

## Train

From the repo root:

    python -m sae.train --features /data/nmep-sae/data/acts.npy \
        --split-json /data/nmep-sae/data/split.json \
        --expansion 8 --k 32 --epochs 50 --wandb --out /data/nmep-sae/ckpts/sae_k32_x8.pt

- `acts.npy` is `[1449, 256, 384]`: block-10 patch tokens, CLS + registers already dropped.
- `--split-json` trains on the 1200 `train` images and validates on the 249 `analysis` images.
- Features can also be `.pt` or `.h5`. If they still include CLS + 4 registers, add `--drop-prefix 5`.
- Main metric: **FVU** (fraction of variance unexplained). Lower is better. Also watch the fraction of dead latents.

## Use a trained SAE (for viz)

    from sae.model import TopKSAE
    sae = TopKSAE.load("sae_ckpt.pt")
    z = sae.encode(patch_feats)        # [n_patches, n_latents], exactly k nonzero per row

Flattened row `r` corresponds to image `r // 256`, patch `r % 256`, which sits at
grid position `(row, col) = divmod(r % 256, 16)` for 224x224 inputs.
The checkpoint also stores `latent_freq`, the fraction of patches each latent fires on.

## Sanity check

    python -m sae.sanity_check   # trains on synthetic data with known features; ~3 min on CPU
