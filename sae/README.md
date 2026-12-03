# TopK SAE

TopK sparse autoencoder (Gao et al., 2024) trained on frozen DINOv2 patch tokens.

## Train

From the repo root:

    python -m sae.train --features /data/nmep-sae/data/<features file> \
        --drop-prefix 5 --expansion 8 --k 32 --epochs 50 --wandb --out sae_ckpt.pt

- Features can be `.npy`, `.pt` or `.h5`, shaped `[n_images, n_tokens, 384]` (preferred) or `[n_tokens, 384]`.
- `--drop-prefix 5` drops the CLS + 4 register tokens if extraction saved them.
- Validation holds out whole images (5% by default).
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
