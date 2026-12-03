"""Train a TopK SAE on saved DINOv2 patch features.

Run from the repo root, e.g. on Honeydew:

    python -m sae.train --features /data/nmep-sae/data/features_layer9.npy \
        --drop-prefix 5 --expansion 8 --k 32 --epochs 50 --wandb

The checkpoint (--out) stores the weights, config, and per-latent firing frequency.
Load it with TopKSAE.load(path).
"""

import argparse
import json
import math
import time

import torch

from sae.data import load_patch_tokens, split_by_image, split_from_json
from sae.model import TopKSAE


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--features", required=True, help=".npy / .pt / .h5 of DINOv2 patch tokens")
    p.add_argument("--key", default=None, help="dataset key inside .h5 / dict .pt files")
    p.add_argument("--drop-prefix", type=int, default=0,
                   help="tokens to drop at the start of each image (5 = CLS + 4 registers)")
    p.add_argument("--expansion", type=int, default=8, help="n_latents = expansion * d_in")
    p.add_argument("--k", type=int, default=32, help="active latents per patch")
    p.add_argument("--k-aux", type=int, default=None, help="AuxK latents (default d_in/2)")
    p.add_argument("--aux-coef", type=float, default=1 / 32)
    p.add_argument("--dead-tokens", type=int, default=None,
                   help="latent counts as dead after this many tokens without firing "
                        "(default: ~1 epoch of training tokens)")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--warmup-steps", type=int, default=100)
    p.add_argument("--split-json", default=None,
                   help="team split file: train on 'train' images, validate on 'analysis' images")
    p.add_argument("--val-frac", type=float, default=0.05,
                   help="random held-out image fraction (only used without --split-json)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--out", default="sae_ckpt.pt")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb-entity", default="nmep-final-proj")
    p.add_argument("--wandb-project", default="dinov2-sae")
    p.add_argument("--run-name", default=None)
    return p.parse_args()


@torch.no_grad()
def evaluate(model, x, batch_size):
    """FVU, latent firing frequency, and dead fraction over a full tensor."""
    model.eval()
    sq_err, freq = 0.0, torch.zeros(model.n_latents, device=x.device)
    for i in range(0, len(x), batch_size):
        xb = x[i:i + batch_size]
        out = model(xb, aux=False)
        sq_err += (out["x_hat"] - xb).pow(2).sum().item()
        freq += (out["z"] > 0).float().sum(0)
    model.train()
    total_var = (x - x.mean(0)).pow(2).sum().item()
    freq /= len(x)
    return {"fvu": sq_err / total_var, "frac_never_fired": (freq == 0).float().mean().item(),
            "freq": freq.cpu()}


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    dev = torch.device(args.device)

    tokens, grid = load_patch_tokens(args.features, args.key, args.drop_prefix)
    if args.split_json:
        train_x, val_x = split_from_json(tokens, grid, args.split_json)
    else:
        train_x, val_x = split_by_image(tokens, grid, args.val_frac, args.seed)
    train_x, val_x = train_x.to(dev), val_x.to(dev)
    d_in = train_x.shape[1]
    print(f"features {tuple(tokens.shape)}  grid={grid}  train={len(train_x)}  val={len(val_x)}")

    model = TopKSAE(d_in, args.expansion * d_in, args.k, args.k_aux,
                    args.dead_tokens or len(train_x)).to(dev)
    model.init_from_data(train_x)

    steps_per_epoch = math.ceil(len(train_x) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, eps=6.25e-10)  # eps per Gao et al.

    def lr_lambda(step):  # linear warmup, then cosine decay to 10%
        if step < args.warmup_steps:
            return (step + 1) / args.warmup_steps
        t = (step - args.warmup_steps) / max(1, total_steps - args.warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    run = None
    if args.wandb:
        import wandb
        run = wandb.init(entity=args.wandb_entity, project=args.wandb_project, name=args.run_name,
                         config={**vars(args), **model.config(), "grid": grid})

    step, t0 = 0, time.time()
    for epoch in range(args.epochs):
        perm = torch.randperm(len(train_x), device=dev)
        for i in range(0, len(train_x), args.batch_size):
            xb = train_x[perm[i:i + args.batch_size]]
            out = model(xb)
            loss = out["mse"] + args.aux_coef * out["aux_loss"]

            opt.zero_grad(set_to_none=True)
            loss.backward()
            model.remove_parallel_grads()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            model.normalize_decoder()

            if step % args.log_every == 0:
                log = {"train/fvu": out["fvu"].item(), "train/aux_loss": out["aux_loss"].item(),
                       "train/dead_frac": out["n_dead"] / model.n_latents,
                       "lr": sched.get_last_lr()[0], "epoch": epoch}
                print(f"step {step:6d}  ep {epoch:3d}  " +
                      "  ".join(f"{k.split('/')[-1]} {v:.4g}" for k, v in log.items()
                                if k not in ("epoch",)) + f"  ({time.time() - t0:.0f}s)")
                if run:
                    run.log(log, step=step)
            step += 1

        if len(val_x) and (epoch % 5 == 4 or epoch == args.epochs - 1):
            ev = evaluate(model, val_x, args.batch_size)
            print(f"  [val] epoch {epoch}  fvu {ev['fvu']:.4f}  never_fired {ev['frac_never_fired']:.3f}")
            if run:
                run.log({"val/fvu": ev["fvu"], "val/frac_never_fired": ev["frac_never_fired"]}, step=step)

    full = evaluate(model, tokens.to(dev), args.batch_size)
    summary = {"train_fvu": evaluate(model, train_x, args.batch_size)["fvu"],
               "val_fvu": evaluate(model, val_x, args.batch_size)["fvu"] if len(val_x) else None,
               "frac_never_fired_all_data": full["frac_never_fired"]}
    torch.save({"state_dict": model.state_dict(), "config": model.config(), "args": vars(args),
                "grid": grid, "latent_freq": full["freq"], "summary": summary}, args.out)
    print("saved", args.out, json.dumps(summary, indent=2))
    if run:
        run.summary.update(summary)
        run.finish()


if __name__ == "__main__":
    main()
