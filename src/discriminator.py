"""Discriminators."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class EqualConv2d(nn.Module):
    """Convolution with equalized learning rate."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        bias: bool = True
    ):
        super().__init__()
        
        self.weight = nn.Parameter(
            torch.randn(out_channels, in_channels, kernel_size, kernel_size)
        )
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        
        self.scale = 1 / math.sqrt(in_channels * kernel_size ** 2)
        self.stride = stride
        self.padding = padding
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(
            x,
            self.weight * self.scale,
            self.bias,
            stride=self.stride,
            padding=self.padding
        )


class EqualLinear(nn.Module):
    """Linear layer with equalized learning rate."""
    
    def __init__(self, in_dim: int, out_dim: int, bias: bool = True):
        super().__init__()
        
        self.weight = nn.Parameter(torch.randn(out_dim, in_dim))
        self.bias = nn.Parameter(torch.zeros(out_dim)) if bias else None
        
        self.scale = 1 / math.sqrt(in_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight * self.scale, self.bias)


class ConvBlock(nn.Module):
    """Convolution block with LeakyReLU."""
    
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        
        padding = kernel_size // 2
        self.conv = EqualConv2d(in_channels, out_channels, kernel_size, padding=padding)
        self.act = nn.LeakyReLU(0.2)
        self.gain = math.sqrt(2)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x)) * self.gain


class ResidualBlock(nn.Module):
    """Residual block for discriminator."""
    
    def __init__(self, in_channels: int, out_channels: int, downsample: bool = True):
        super().__init__()
        
        self.conv1 = ConvBlock(in_channels, in_channels, kernel_size=3)
        self.conv2 = EqualConv2d(in_channels, out_channels, kernel_size=3, padding=1)
        
        self.skip = EqualConv2d(in_channels, out_channels, kernel_size=1)
        
        self.downsample = downsample
        self.act = nn.LeakyReLU(0.2)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        h = self.conv2(h)
        
        skip = self.skip(x)
        
        out = (h + skip) / math.sqrt(2)
        
        if self.downsample:
            out = F.avg_pool2d(out, 2)
        
        return out


class MinibatchStdDev(nn.Module):
    """Minibatch standard deviation layer."""
    
    def __init__(self, group_size: int = 4, num_features: int = 1):
        super().__init__()
        self.group_size = group_size
        self.num_features = num_features
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = x.shape
        
        # adjust group size if batch is smaller
        group_size = min(batch_size, self.group_size)
        
        if batch_size % group_size != 0:
            group_size = batch_size
        
        # (B, C, H, W) -> (G, B/G, C, H, W)
        y = x.view(group_size, -1, channels, height, width)
        
        y = y.var(dim=0, unbiased=False)  # (B/G, C, H, W)
        
        y = torch.sqrt(y + 1e-8)
        
        y = y.mean(dim=[1, 2, 3], keepdim=True)  # (B/G, 1, 1, 1)
        
        y = y.repeat(group_size, 1, height, width)  # (B, 1, H, W)
        
        return torch.cat([x, y], dim=1)


class Discriminator(nn.Module):
    """StyleGAN2-style discriminator for grayscale SEM images."""
    
    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 64,
        max_channels: int = 512,
        img_resolution: int = 256
    ):
        super().__init__()
        
        assert img_resolution >= 8 and (img_resolution & (img_resolution - 1)) == 0, \
            f"img_resolution must be a power of 2 >= 8, got {img_resolution}"
        
        self.img_resolution = img_resolution
        
        # build resolution list for downsampling: img_resolution, img_resolution/2, ..., 8
        self.resolutions = []
        res = img_resolution
        while res >= 8:
            self.resolutions.append(res)
            res //= 2
        # resolutions = [256, 128, 64, 32, 16, 8] for img_resolution=256
        # resolutions = [128, 64, 32, 16, 8] for img_resolution=128
        
        # channel progression - more channels at lower resolutions
        self.channels = {}
        for i, res in enumerate(self.resolutions):
            multiplier = 2 ** i
            ch = min(base_channels * multiplier, max_channels)
            self.channels[res] = ch
        self.channels[4] = min(base_channels * (2 ** len(self.resolutions)), max_channels)
        
        # FromRGB at input resolution
        self.from_rgb = EqualConv2d(in_channels, self.channels[img_resolution], 1)
        
        self.blocks = nn.ModuleList()
        
        # downsample from each resolution to next (excluding last -> 4)
        for i, res in enumerate(self.resolutions[:-1]):
            in_ch = self.channels[res]
            out_ch = self.channels[res // 2]
            self.blocks.append(ResidualBlock(in_ch, out_ch, downsample=True))
        
        # final block from 8 -> 4
        in_ch = self.channels[8]
        out_ch = self.channels[4]
        self.blocks.append(ResidualBlock(in_ch, out_ch, downsample=True))
        
        self.minibatch_std = MinibatchStdDev()
        self.final_conv = ConvBlock(self.channels[4] + 1, self.channels[4], kernel_size=3)
        self.final_linear = EqualLinear(self.channels[4] * 4 * 4, 1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.leaky_relu(self.from_rgb(x), 0.2) * math.sqrt(2)
        
        for block in self.blocks:
            h = block(h)
        
        h = self.minibatch_std(h)
        h = self.final_conv(h)
        
        h = h.view(h.shape[0], -1)
        out = self.final_linear(h)
        
        return out


class ConditionalDiscriminator(nn.Module):
    """Deprecated"""
    
    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 64,
        max_channels: int = 512,
        cond_dim: int = 14,
        img_resolution: int = 256
    ):
        super().__init__()
        self._proj_disc = ProjectionDiscriminator(
            in_channels=in_channels,
            base_channels=base_channels,
            max_channels=max_channels,
            comp_dim=9,
            mech_dim=3,
            cond_dim=2,
            img_resolution=img_resolution
        )
    
    def forward(self, x: torch.Tensor, cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        # split concatenated condition back into parts
        if cond is not None:
            comp = cond[:, :9]
            mech = cond[:, 9:12]
            test_cond = cond[:, 12:14]
            return self._proj_disc(x, comp=comp, mech=mech, cond=test_cond)
        return self._proj_disc(x)


class ProjectionDiscriminator(nn.Module):
    """Multimodal Projection Discriminator (PoE-GAN style)."""
    
    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 64,
        max_channels: int = 512,
        comp_dim: int = 9,      # Composition features
        mech_dim: int = 3,      # Mechanical properties
        cond_dim: int = 2,      # Test conditions (magnification, temperature)
        img_resolution: int = 256
    ):
        super().__init__()
        
        assert img_resolution >= 8 and (img_resolution & (img_resolution - 1)) == 0, \
            f"img_resolution must be a power of 2 >= 8, got {img_resolution}"
        
        self.img_resolution = img_resolution
        
        self.resolutions = []
        res = img_resolution
        while res >= 8:
            self.resolutions.append(res)
            res //= 2
        
        self.channels = {}
        for i, res in enumerate(self.resolutions):
            multiplier = 2 ** i
            ch = min(base_channels * multiplier, max_channels)
            self.channels[res] = ch
        self.channels[4] = min(base_channels * (2 ** len(self.resolutions)), max_channels)
        
        # feature dimension for projection (after final conv, before linear)
        self.feature_dim = self.channels[4]
        
        self.from_rgb = EqualConv2d(in_channels, self.channels[img_resolution], 1)
        
        self.blocks = nn.ModuleList()
        
        for res in self.resolutions[:-1]:
            in_ch = self.channels[res]
            out_ch = self.channels[res // 2]
            self.blocks.append(ResidualBlock(in_ch, out_ch, downsample=True))
        
        # 8 -> 4
        self.blocks.append(ResidualBlock(self.channels[8], self.channels[4], downsample=True))
        
        self.minibatch_std = MinibatchStdDev()
        self.final_conv = ConvBlock(self.channels[4] + 1, self.channels[4], kernel_size=3)
        
        # unconditional score: g(x)
        self.final_linear = EqualLinear(self.channels[4] * 4 * 4, 1)
        
        # projection embeddings for each modality
        # each embeds condition to same dimension as image features
        
        self.embed_comp = nn.Sequential(
            EqualLinear(comp_dim, 256),
            nn.LeakyReLU(0.2),
            EqualLinear(256, self.feature_dim)
        )
        
        self.embed_mech = nn.Sequential(
            EqualLinear(mech_dim, 256),
            nn.LeakyReLU(0.2),
            EqualLinear(256, self.feature_dim)
        )
        
        self.embed_cond = nn.Sequential(
            EqualLinear(cond_dim, 256),
            nn.LeakyReLU(0.2),
            EqualLinear(256, self.feature_dim)
        )
    
    def get_image_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract image features for projection."""
        h = F.leaky_relu(self.from_rgb(x), 0.2) * math.sqrt(2)
        
        for block in self.blocks:
            h = block(h)
        
        # final conv (after minibatch std)
        h = self.minibatch_std(h)
        h = self.final_conv(h)
        
        # global average pool to get feature vector
        # h is (B, C, 4, 4), pool to (B, C)
        h_pooled = h.mean(dim=[2, 3])  # (B, feature_dim)
        
        return h, h_pooled
    
    def forward(
        self,
        x: torch.Tensor,
        comp: Optional[torch.Tensor] = None,
        mech: Optional[torch.Tensor] = None,
        cond: Optional[torch.Tensor] = None,
        use_comp: Optional[torch.Tensor] = None,
        use_mech: Optional[torch.Tensor] = None,
        use_cond: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        h_spatial, h_pooled = self.get_image_features(x)
        
        # unconditional score: g(x)
        h_flat = h_spatial.view(h_spatial.shape[0], -1)
        score = self.final_linear(h_flat)  # (B, 1)
        
        # score += h(x)^T @ embed(y) for each modality
        # if use_* mask provided, zero out projection for samples where G didn't use that modality
        
        if comp is not None:
            e_comp = self.embed_comp(comp)  # (B, feature_dim)
            # inner product: sum over feature dimension
            proj_comp = (h_pooled * e_comp).sum(dim=1, keepdim=True)  # (B, 1)
            if use_comp is not None:
                proj_comp = proj_comp * use_comp.float().unsqueeze(1)
            score = score + proj_comp
        
        if mech is not None:
            e_mech = self.embed_mech(mech)  # (B, feature_dim)
            proj_mech = (h_pooled * e_mech).sum(dim=1, keepdim=True)  # (B, 1)
            if use_mech is not None:
                proj_mech = proj_mech * use_mech.float().unsqueeze(1)
            score = score + proj_mech
        
        if cond is not None:
            e_cond = self.embed_cond(cond)  # (B, feature_dim)
            proj_cond = (h_pooled * e_cond).sum(dim=1, keepdim=True)  # (B, 1)
            if use_cond is not None:
                proj_cond = proj_cond * use_cond.float().unsqueeze(1)
            score = score + proj_cond
        
        return score
