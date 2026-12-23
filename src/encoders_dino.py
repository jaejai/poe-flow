"""
DINOv2-based image encoder for PoE-GAN (replaces encoders_v2.ImageEncoder).

Gives (mu, logvar) of size latent_dim from a frozen DINOv2 backbone.

Readout = concat(CLS token, mean of patch tokens) -> MLP head -> (mu, logvar).
CLS carries global context and the patch mean carries local texture.

Input x is (B, 1, H, W) in [0, 1].
"""

import contextlib
import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

# DINOv2 warns once per layer when xFormers is missing (it falls back to the
# standard attention, same output)
warnings.filterwarnings("ignore", message="xFormers is not available")


class DINOv2ImageEncoder(nn.Module):
    def __init__(
        self,
        dino: nn.Module,
        embed_dim: int = 384,      # vits14=384, vitb14=768
        latent_dim: int = 256,
        dino_res: int = 252,       # multiple of 14 (=14*18)
        use_cls: bool = True,
        use_patch_mean: bool = True,
        freeze: bool = True,
        infer_chunk: int = 16,     # max images per backbone pass at inference
        **kwargs,                  # ImageEncoder kwargs (in_channels, base_channels, img_resolution) are ignored
    ):
        super().__init__()
        assert use_cls or use_patch_mean, "need at least one readout"
        self.infer_chunk = int(infer_chunk)

        # backbone is not registered as a submodule: it stays out of state_dict(),
        # parameters() and EMA, and has to be moved to the device by the caller
        object.__setattr__(self, "dino", dino)
        self.freeze = freeze
        if freeze:
            for p in self.dino.parameters():
                p.requires_grad_(False)
            self.dino.eval()

        self.use_cls = use_cls
        self.use_patch_mean = use_patch_mean
        self.dino_res = dino_res

        in_dim = embed_dim * (int(use_cls) + int(use_patch_mean))

        # ImageNet normalization (DINOv2 was trained with it)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        self.head = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
        )
        self.fc_mu = nn.Linear(512, latent_dim)
        self.fc_logvar = nn.Linear(512, latent_dim)

        # start with low variance (high precision damped by the tanh clamp below)
        nn.init.zeros_(self.fc_logvar.weight)
        nn.init.constant_(self.fc_logvar.bias, -2.0)

    def train(self, mode: bool = True):
        # keep the frozen backbone in eval mode even when the parent goes train()
        super().train(mode)
        if self.freeze:
            self.dino.eval()
        return self

    def _encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        x = F.interpolate(x, size=(self.dino_res, self.dino_res),
                          mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std

        ctx = torch.no_grad() if self.freeze else contextlib.nullcontext()
        with ctx:
            out = self.dino.forward_features(x)

        feats = []
        if self.use_cls:
            feats.append(out["x_norm_clstoken"])            # (B, embed_dim)
        if self.use_patch_mean:
            feats.append(out["x_norm_patchtokens"].mean(1))  # (B, embed_dim)
        f = torch.cat(feats, dim=1)

        h = self.head(f)
        mu = self.fc_mu(h)
        # smooth logvar clamp, keeps PoE precision bounded (same as encoders_v2)
        logvar = 10.0 * torch.tanh(self.fc_logvar(h) / 10.0)
        return mu, logvar

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # without grad (eval) large batches go through in chunks of infer_chunk
        # to limit GPU memory; with grad it is a single pass
        B = x.shape[0]
        if self.training or torch.is_grad_enabled() or B <= self.infer_chunk:
            return self._encode(x)
        mus, lvs = [], []
        for s in range(0, B, self.infer_chunk):
            mu, lv = self._encode(x[s:s + self.infer_chunk])
            mus.append(mu); lvs.append(lv)
        return torch.cat(mus, dim=0), torch.cat(lvs, dim=0)
