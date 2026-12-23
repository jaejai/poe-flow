"""
NVIDIA StyleGAN2-ADA image decoder for PoE-GAN (replaces StyleImageDecoder).

The ADA generator is built from code with the ffhq-256 settings, so the .pkl is
only needed to initialize from the pretrained weights. With pretrained_ckpt=None
the weights are random and a trained checkpoint can be loaded afterwards.

The PoE style vector w (@style_dim) is adapted to W(512) and broadcast to all
synthesis layers (bypassing ADA's mapping net). RGB(3) output -> grayscale -> [0,1].

Same interface as StyleImageDecoder: forward(w, noise=None) -> (B,1,256,256) in [0,1].
ADA is under the NVIDIA Source Code License (non-commercial / research).
"""

import torch
import torch.nn as nn

from ada_quiet import setup_ada as _setup_ada  # sys.path and ADA warnings
_setup_ada()
import legacy                                   # noqa: E402  (reads the pretrained .pkl)
from training.networks import Generator as _ADAGenerator  # noqa: E402

# ffhq-res256 config, taken from the ADA .pkl
_ADA_G_KWARGS = dict(
    z_dim=512, c_dim=0, w_dim=512, img_resolution=256, img_channels=3,
    mapping_kwargs=dict(num_layers=8, embed_features=None, layer_features=512,
                        activation="lrelu", lr_multiplier=0.01, w_avg_beta=0.995),
    synthesis_kwargs=dict(channel_base=16384, channel_max=512, num_fp16_res=4,
                          conv_clamp=256, architecture="skip",
                          resample_filter=[1, 3, 3, 1], use_noise=True, activation="lrelu"),
)


class ADAStyleGAN2Decoder(nn.Module):
    def __init__(
        self,
        style_dim: int = 256,
        w_dim: int = 512,
        out_channels: int = 1,
        pretrained_ckpt: str = None,   # ADA .pkl -> load pretrained G weights; None -> random init
        adapt_layers: int = 2,
        adapt_hidden: int = 512,
        adapt_init_scale: float = 0.01,
        infer_chunk: int = 16,         # max batch per synthesis pass at inference
        **kwargs,
    ):
        super().__init__()
        self.style_dim = style_dim
        self.out_channels = out_channels
        self.img_resolution = 256
        self.infer_chunk = int(infer_chunk)

        self.g = _ADAGenerator(**_ADA_G_KWARGS)          
        if pretrained_ckpt is not None:
            self._load_pretrained_weights(pretrained_ckpt)
        for p in self.g.parameters():                    # full fine-tuning
            p.requires_grad_(True)
        self.num_ws = self.g.num_ws

        self.adapt = self._build_adapt(style_dim, w_dim, adapt_layers, adapt_hidden)
        self.to_gray = nn.Conv2d(3, out_channels, 1) if out_channels != 3 else nn.Identity()

        # init adapter's final layer toward w_avg (0 for random init; pretrained w_avg if loaded)
        with torch.no_grad():
            w_avg = self.g.mapping.w_avg.detach().clone()
            last = self._last_linear(self.adapt)
            last.weight.mul_(adapt_init_scale)
            last.bias.copy_(w_avg)

    def _load_pretrained_weights(self, ckpt_path: str):
        with open(ckpt_path, "rb") as f:
            data = legacy.load_network_pkl(f)
        src = data.get("G_ema", data.get("G"))
        self.g.load_state_dict(src.state_dict())          # copy pretrained weights
        print("[ADAStyleGAN2Decoder] initialized G from pretrained .pkl (G_ema)")

    @staticmethod
    def _build_adapt(in_dim, w_dim, n_layers, hidden):
        n_layers = max(1, int(n_layers))
        if n_layers == 1:
            return nn.Linear(in_dim, w_dim)
        mods, d = [], in_dim
        for _ in range(n_layers - 1):
            mods += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.2)]
            d = hidden
        mods += [nn.Linear(d, w_dim)]
        return nn.Sequential(*mods)

    @staticmethod
    def _last_linear(m):
        return m if isinstance(m, nn.Linear) else [x for x in m if isinstance(x, nn.Linear)][-1]

    def get_noise(self, batch_size, device):
        return None

    def _synthesize(self, w: torch.Tensor) -> torch.Tensor:
        W = self.adapt(w)                               # (B, w_dim)
        ws = W.unsqueeze(1).repeat(1, self.num_ws, 1)   # (B, num_ws, w_dim)
        img = self.g.synthesis(ws, noise_mode="random", force_fp32=True)  # (B,3,256,256) ~[-1,1]
        img = self.to_gray(img)
        return torch.sigmoid(img)                       # -> [0,1]

    def forward(self, w: torch.Tensor, noise=None) -> torch.Tensor:
        # without grad (eval) large batches are synthesized in chunks of infer_chunk
        # to limit GPU memory; with grad it is a single pass
        B = w.shape[0]
        if self.training or torch.is_grad_enabled() or B <= self.infer_chunk:
            return self._synthesize(w)
        outs = [self._synthesize(w[s:s + self.infer_chunk]) for s in range(0, B, self.infer_chunk)]
        return torch.cat(outs, dim=0)
