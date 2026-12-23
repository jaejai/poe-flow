"""
Projection-conditional discriminator on the NVIDIA StyleGAN2-ADA discriminator
(replaces discriminator.ProjectionDiscriminator).

The ADA discriminator is built from code with the ffhq-256 settings, so the .pkl
is only needed to initialize from the pretrained weights.

Per-modality projection conditioning (embedding heads inside D, use_* masks).
Grayscale input -> repeat 3ch -> [-1,1].

forward has the same signature as ProjectionDiscriminator.
ADA is under the NVIDIA Source Code License (non-commercial / research).
"""

import torch
import torch.nn as nn
from typing import Optional

from ada_quiet import setup_ada as _setup_ada
_setup_ada()
import legacy                                            # noqa: E402  (reads the pretrained .pkl)
from training.networks import Discriminator as _ADADiscriminator  # noqa: E402

# ffhq-res256 D config, taken from the ADA .pkl
_ADA_D_KWARGS = dict(
    c_dim=0, img_resolution=256, img_channels=3, architecture="resnet",
    channel_base=16384, channel_max=512, num_fp16_res=4, conv_clamp=256, cmap_dim=None,
    block_kwargs=dict(activation="lrelu", resample_filter=[1, 3, 3, 1], freeze_layers=0),
    mapping_kwargs=dict(num_layers=0, embed_features=None, layer_features=None,
                        activation="lrelu", lr_multiplier=0.1),
    epilogue_kwargs=dict(mbstd_group_size=8, mbstd_num_channels=1, activation="lrelu"),
)


class ADAProjectionDiscriminator(nn.Module):
    def __init__(
        self,
        comp_dim: int = 9,
        mech_dim: int = 3,
        cond_dim: int = 2,
        pretrained_ckpt: str = None,   # ADA .pkl -> load pretrained D weights; None -> random init
        **kwargs,
    ):
        super().__init__()
        self.d = _ADADiscriminator(**_ADA_D_KWARGS)      
        if pretrained_ckpt is not None:
            self._load_pretrained_weights(pretrained_ckpt)
        for p in self.d.parameters():                    # full fine-tuning
            p.requires_grad_(True)

        self.feature_dim = self.d.b4.fc.weight.shape[0]  # post-fc feature width (channels_dict[4]=512)
        # minibatch-stddev over the whole minibatch (works with odd batch sizes)
        if self.d.b4.mbstd is not None:
            self.d.b4.mbstd.group_size = None

        def head(in_dim):
            return nn.Sequential(
                nn.Linear(in_dim, 256), nn.LeakyReLU(0.2),
                nn.Linear(256, self.feature_dim),
            )
        self.embed_comp = head(comp_dim)
        self.embed_mech = head(mech_dim)
        self.embed_cond = head(cond_dim)

    def _load_pretrained_weights(self, ckpt_path: str):
        with open(ckpt_path, "rb") as f:
            data = legacy.load_network_pkl(f)
        self.d.load_state_dict(data["D"].state_dict())
        print("[ADAProjectionDiscriminator] initialized D from pretrained .pkl")

    def _features(self, img: torch.Tensor):
        D = self.d
        x = None
        for res in D.block_resolutions:
            x, img = getattr(D, f"b{res}")(x, img, force_fp32=True)
        ep = D.b4
        x = x.to(torch.float32)
        if ep.architecture == "skip":
            x = x + ep.fromrgb(img)
        if ep.mbstd is not None:
            x = ep.mbstd(x)
        x = ep.conv(x)
        h = ep.fc(x.flatten(1))       # (B, feature_dim)
        score = ep.out(h)             # (B, 1)   (cmap_dim==0 for unconditional D)
        return score, h

    def forward(
        self,
        x: torch.Tensor,
        comp: Optional[torch.Tensor] = None,
        mech: Optional[torch.Tensor] = None,
        cond: Optional[torch.Tensor] = None,
        use_comp: Optional[torch.Tensor] = None,
        use_mech: Optional[torch.Tensor] = None,
        use_cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        x = x * 2.0 - 1.0            # [0,1] -> [-1,1] (ADA input convention)

        score, h = self._features(x)

        if comp is not None:
            proj = (h * self.embed_comp(comp)).sum(dim=1, keepdim=True)
            if use_comp is not None:
                proj = proj * use_comp.float().unsqueeze(1)
            score = score + proj
        if mech is not None:
            proj = (h * self.embed_mech(mech)).sum(dim=1, keepdim=True)
            if use_mech is not None:
                proj = proj * use_mech.float().unsqueeze(1)
            score = score + proj
        if cond is not None:
            proj = (h * self.embed_cond(cond)).sum(dim=1, keepdim=True)
            if use_cond is not None:
                proj = proj * use_cond.float().unsqueeze(1)
            score = score + proj

        return score
