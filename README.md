# DINOv2 Sparse Autoencoder (NMEP Fall 2026)

TopK sparse autoencoder on frozen DINOv2 ViT-S/14 (with registers) patch tokens, trained on NYU Depth v2.

Team: Luise Haller, Kavya Gupta, Ananya Pradhan, Saanvi Sheoran

## Layout

- `extract/`: NYU preprocessing + DINOv2 feature extraction
- `sae/`: TopK SAE training
- `viz/`: feature galleries, top-activating patches

## Setup

    pip install -r requirements.txt

Data lives on Honeydew in `/data/nmep-sae/data/` and is never committed.
