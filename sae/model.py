"""TopK sparse autoencoder (Gao et al., 2024, "Scaling and evaluating sparse autoencoders").

    z     = TopK(W_enc (x - b_dec) + b_enc)       # keep only the k largest pre-activations
    x_hat = W_dec^T z + b_dec

- No L1 penalty: sparsity is fixed at exactly k active latents per token.
- Decoder rows are kept at unit norm, so a latent's activation value is its "strength".
- AuxK loss revives dead latents by asking them to explain the main reconstruction error.
- Inputs are rescaled so E||x||^2 = d_in; the scale is stored in the model, so
  encode()/forward() take raw DINOv2 features.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TopKSAE(nn.Module):
    def __init__(self, d_in: int, n_latents: int, k: int, k_aux: int | None = None,
                 dead_tokens_threshold: int = 1_000_000):
        super().__init__()
        self.d_in, self.n_latents, self.k = d_in, n_latents, k
        self.k_aux = k_aux if k_aux is not None else d_in // 2
        self.dead_tokens_threshold = dead_tokens_threshold

        W = torch.randn(n_latents, d_in)
        W = W / W.norm(dim=1, keepdim=True)
        self.W_dec = nn.Parameter(W.clone())             # [n_latents, d_in], unit-norm rows
        self.W_enc = nn.Parameter(W.clone())             # tied at init (Gao et al.)
        self.b_enc = nn.Parameter(torch.zeros(n_latents))
        self.b_dec = nn.Parameter(torch.zeros(d_in))

        self.register_buffer("input_scale", torch.tensor(1.0))
        # how many tokens since each latent last fired (for dead-latent detection)
        self.register_buffer("tokens_since_fired", torch.zeros(n_latents, dtype=torch.long))

    # ---------- setup ----------
    @torch.no_grad()
    def init_from_data(self, x: torch.Tensor):
        """Set input scale so E||x/s||^2 = d_in, and b_dec to the mean of the scaled data."""
        x = x.float()
        self.input_scale.fill_((x.pow(2).sum(-1).mean() / self.d_in).sqrt().item())
        self.b_dec.copy_((x / self.input_scale).mean(0))

    # ---------- core ----------
    def pre_acts(self, x_scaled: torch.Tensor) -> torch.Tensor:
        return (x_scaled - self.b_dec) @ self.W_enc.T + self.b_enc

    def topk(self, pre: torch.Tensor, k: int) -> torch.Tensor:
        vals, idx = pre.topk(k, dim=-1)
        return torch.zeros_like(pre).scatter_(-1, idx, F.relu(vals))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Raw DINOv2 features [..., d_in] -> sparse latent activations [..., n_latents]."""
        return self.topk(self.pre_acts(x / self.input_scale), self.k)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Latents -> reconstruction in the original (unscaled) feature space."""
        return (z @ self.W_dec + self.b_dec) * self.input_scale

    def forward(self, x: torch.Tensor, aux: bool = True) -> dict:
        xs = x / self.input_scale
        pre = self.pre_acts(xs)
        z = self.topk(pre, self.k)
        xs_hat = z @ self.W_dec + self.b_dec
        out = {"z": z, "x_hat": xs_hat * self.input_scale}

        # losses are computed in the scaled space so they are comparable across layers
        mse = (xs_hat - xs).pow(2).sum(-1).mean()
        out["mse"] = mse
        out["fvu"] = mse / (xs - xs.mean(0)).pow(2).sum(-1).mean()

        if self.training:
            with torch.no_grad():
                fired = (z > 0).any(0)
                self.tokens_since_fired += x.shape[0]
                self.tokens_since_fired[fired] = 0

        out["aux_loss"] = xs.new_zeros(())
        dead = self.tokens_since_fired > self.dead_tokens_threshold
        out["n_dead"] = int(dead.sum())
        if aux and self.training and dead.any():
            k_aux = min(self.k_aux, int(dead.sum()))
            residual = (xs - xs_hat).detach()
            z_aux = self.topk(pre.masked_fill(~dead, float("-inf")), k_aux)
            res_hat = z_aux @ self.W_dec
            aux_mse = (res_hat - residual).pow(2).sum(-1).mean()
            out["aux_loss"] = aux_mse / residual.pow(2).sum(-1).mean().clamp_min(1e-8)
        return out

    # ---------- decoder norm constraint ----------
    @torch.no_grad()
    def remove_parallel_grads(self):
        """Call before optimizer.step(): drop the gradient part that would change row norms."""
        if self.W_dec.grad is not None:
            W = self.W_dec
            self.W_dec.grad -= (self.W_dec.grad * W).sum(1, keepdim=True) * W

    @torch.no_grad()
    def normalize_decoder(self):
        """Call after optimizer.step()."""
        self.W_dec /= self.W_dec.norm(dim=1, keepdim=True).clamp_min(1e-8)

    # ---------- save / load ----------
    def config(self) -> dict:
        return dict(d_in=self.d_in, n_latents=self.n_latents, k=self.k, k_aux=self.k_aux,
                    dead_tokens_threshold=self.dead_tokens_threshold)

    @classmethod
    def load(cls, path: str, map_location="cpu") -> "TopKSAE":
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
        model = cls(**ckpt["config"])
        model.load_state_dict(ckpt["state_dict"])
        return model.eval()
