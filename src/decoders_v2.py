"""Tabular and image decoders."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


# MLP Decoders for Tabular Data
# fixed to include resblock. Old MLP Encoder is now MLPEncoder0
class TabularResBlock(nn.Module):
    """Residual block for tabular data."""
    
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        
        self.linear1 = nn.Linear(in_dim, out_dim)
        self.norm1 = nn.LayerNorm(out_dim)
        self.linear2 = nn.Linear(out_dim, out_dim)
        self.norm2 = nn.LayerNorm(out_dim)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout)
        
        if in_dim != out_dim:
            self.skip = nn.Sequential(
                nn.Linear(in_dim, out_dim),
                nn.LayerNorm(out_dim)
            )
        else:
            self.skip = nn.Identity()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.skip(x)
        out = self.act(self.norm1(self.linear1(x)))
        out = self.dropout(out)
        out = self.norm2(self.linear2(out))
        out = self.act(out + identity)
        return out

class MLPDecoder_large(nn.Module):
    """ResNet-style MLP decoder for tabular data."""
    
    def __init__(
        self,
        style_dim: int = 256,
        output_dim: int = 9,
        hidden_dims: list = None,
        dropout: float = 0.1
    ):
        super().__init__()
        
        if hidden_dims is None:
            hidden_dims = [256, 128]
        
        self.style_dim = style_dim
        self.output_dim = output_dim
        
        self.blocks = nn.ModuleList()
        in_dim = style_dim
        for h_dim in hidden_dims:
            self.blocks.append(TabularResBlock(in_dim, h_dim, dropout=dropout))
            in_dim = h_dim
        
        # output layer (no activation for regression)
        self.output = nn.Linear(hidden_dims[-1], output_dim)
    
    def forward(self, w: torch.Tensor) -> torch.Tensor:
        h = w
        for block in self.blocks:
            h = block(h)
        return self.output(h)
    
class MLPDecoder(nn.Module):
    """Simple MLP decoder for tabular data from style vector w."""
    
    def __init__(
        self,
        style_dim: int = 256,
        output_dim: int = 9,
        hidden_dims: list = None,
        dropout: float = 0.1
    ):
        super().__init__()
        
        if hidden_dims is None:
            hidden_dims = [256, 128]
        
        self.style_dim = style_dim
        self.output_dim = output_dim
        
        layers = []
        in_dim = style_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.LayerNorm(h_dim),
                nn.SiLU(),
                nn.Dropout(dropout)
            ])
            in_dim = h_dim
        
        # output layer (no activation for regression)
        layers.append(nn.Linear(hidden_dims[-1], output_dim))
        
        self.decoder = nn.Sequential(*layers)
    
    def forward(self, w: torch.Tensor) -> torch.Tensor:
        return self.decoder(w)


class CompositionDecoder(nn.Module):
    """Decoder for alloy composition (9 elements) from style vector."""
    
    def __init__(self, style_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.decoder = MLPDecoder(
            style_dim=style_dim,
            output_dim=9,
            hidden_dims=[256, 256, 128],
            dropout=dropout
        )
    
    def forward(self, w: torch.Tensor) -> torch.Tensor:
        return self.decoder(w)


class MechanicalDecoder(nn.Module):
    """Decoder for mechanical properties (yield, UTS, elongation) from style vector."""
    
    def __init__(self, style_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.decoder = MLPDecoder(
            style_dim=style_dim,
            output_dim=3,
            hidden_dims=[256, 128, 64],
            dropout=dropout
        )
    
    def forward(self, w: torch.Tensor) -> torch.Tensor:
        return self.decoder(w)


class ConditionDecoder(nn.Module):
    """Decoder for test conditions (magnification, test_temp_C) from style vector."""
    
    def __init__(self, style_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.decoder = MLPDecoder(
            style_dim=style_dim,
            output_dim=2,  # [log10(magnification), test_temp_C]
            hidden_dims=[256, 128, 64],
            dropout=dropout
        )
    
    def forward(self, w: torch.Tensor) -> torch.Tensor:
        return self.decoder(w)


class EqualLinear(nn.Module):
    """Linear layer with equalized learning rate."""
    
    def __init__(self, in_dim: int, out_dim: int, bias: bool = True, lr_mul: float = 1.0):
        super().__init__()
        
        self.weight = nn.Parameter(torch.randn(out_dim, in_dim) / lr_mul)
        self.bias = nn.Parameter(torch.zeros(out_dim)) if bias else None
        
        self.scale = (1 / math.sqrt(in_dim)) * lr_mul
        self.lr_mul = lr_mul
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.linear(x, self.weight * self.scale, self.bias * self.lr_mul if self.bias is not None else None)
        return out


class ModulatedConv2d(nn.Module):
    """Modulated convolution from StyleGAN2."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        style_dim: int,
        demodulate: bool = True,
        upsample: bool = False
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.demodulate = demodulate
        self.upsample = upsample
        
        self.weight = nn.Parameter(
            torch.randn(out_channels, in_channels, kernel_size, kernel_size)
        )
        self.scale = 1 / math.sqrt(in_channels * kernel_size ** 2)
        
        self.modulation = EqualLinear(style_dim, in_channels, bias=True)
        
        self.padding = kernel_size // 2
    
    def forward(self, x: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        
        # get style modulation: (B, in_channels)
        style_mod = self.modulation(style)
        
        # modulate weights: weight * (1 + style)
        # weight: (out_ch, in_ch, k, k) -> (1, out_ch, in_ch, k, k)
        weight = self.weight.unsqueeze(0) * self.scale
        # style_mod: (B, in_ch) -> (B, 1, in_ch, 1, 1)
        weight = weight * (style_mod.view(batch_size, 1, -1, 1, 1) + 1)
        
        # Demodulate (normalize by std across input channels)
        if self.demodulate:
            demod = torch.rsqrt(weight.pow(2).sum([2, 3, 4]) + 1e-8)
            weight = weight * demod.view(batch_size, self.out_channels, 1, 1, 1)
        
        # reshape for grouped convolution (use reshape instead of view for non-contiguous tensors)
        # x: (B, in_ch, H, W) -> (1, B*in_ch, H, W)
        x = x.contiguous().reshape(1, batch_size * self.in_channels, x.shape[2], x.shape[3])
        # weight: (B, out_ch, in_ch, k, k) -> (B*out_ch, in_ch, k, k)
        weight = weight.reshape(batch_size * self.out_channels, self.in_channels, 
                            self.kernel_size, self.kernel_size)
        
        if self.upsample:
            x = F.interpolate(x.reshape(batch_size, self.in_channels, x.shape[2], x.shape[3]), 
                            scale_factor=2, mode='bilinear', align_corners=False)
            x = x.reshape(1, batch_size * self.in_channels, x.shape[2], x.shape[3])
        
        out = F.conv2d(x, weight, padding=self.padding, groups=batch_size)
        
        # reshape back: (1, B*out_ch, H, W) -> (B, out_ch, H, W)
        out = out.reshape(batch_size, self.out_channels, out.shape[2], out.shape[3])
        
        return out


class NoiseInjection(nn.Module):
    """Per-pixel noise injection with learnable scale."""
    
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))
    
    def forward(self, x: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        if noise is None:
            batch_size, _, height, width = x.shape
            noise = torch.randn(batch_size, 1, height, width, device=x.device)
        
        return x + self.weight * noise


class StyleBlock(nn.Module):
    """Single StyleGAN block"""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        style_dim: int,
        upsample: bool = False
    ):
        super().__init__()
        
        self.conv = ModulatedConv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=3,
            style_dim=style_dim,
            upsample=upsample
        )
        self.noise = NoiseInjection()
        self.act = nn.LeakyReLU(0.2)
        self.activation_gain = math.sqrt(2)

    def forward(
        self,
        x: torch.Tensor,
        style: torch.Tensor,
        noise: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        x = self.conv(x, style)
        x = self.noise(x, noise)
        x = self.act(x)
        x = x * self.activation_gain
        return x


class ToRGB(nn.Module):
    """Convert features to RGB/grayscale output."""
    
    def __init__(self, in_channels: int, out_channels: int, style_dim: int):
        super().__init__()
        self.conv = ModulatedConv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
            style_dim=style_dim,
            demodulate=False
        )
    
    def forward(self, x: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
        return self.conv(x, style)


class StyleImageDecoder(nn.Module):
    """StyleGAN-like decoder for SEM images."""
    
    def __init__(
        self,
        style_dim: int = 256,
        out_channels: int = 1,
        base_channels: int = 512,
        max_channels: int = 512,
        img_resolution: int = 256
    ):
        super().__init__()
        
        assert img_resolution >= 8 and (img_resolution & (img_resolution - 1)) == 0, \
            f"img_resolution must be a power of 2 >= 8, got {img_resolution}"
        
        self.style_dim = style_dim
        self.out_channels = out_channels
        self.img_resolution = img_resolution
        
        # learned constant: starting point for synthesis
        self.const = nn.Parameter(torch.randn(1, base_channels, 4, 4))
        
        # build resolution list: 8, 16, 32, ..., img_resolution
        self.resolutions = []
        res = 8
        while res <= img_resolution:
            self.resolutions.append(res)
            res *= 2
        
        # channel progression - more channels at lower resolutions
        self.channels = {4: min(base_channels, max_channels)}
        for res in self.resolutions:
            if res <= 16:
                ch = min(base_channels, max_channels)
            else:
                factor = res // 16
                ch = min(base_channels // factor, max_channels)
                ch = max(ch, 32)
            self.channels[res] = ch
        
        # initial processing at 4x4
        self.conv1 = StyleBlock(base_channels, self.channels[4], style_dim)
        
        self.blocks = nn.ModuleList()
        self.to_rgbs = nn.ModuleList()
        
        in_ch = self.channels[4]
        
        for res in self.resolutions:
            out_ch = self.channels[res]
            
            # two style blocks per resolution (with upsample in first)
            self.blocks.append(nn.ModuleList([
                StyleBlock(in_ch, out_ch, style_dim, upsample=True),
                StyleBlock(out_ch, out_ch, style_dim, upsample=False)
            ]))
            
            # ToRGB at each resolution (for skip connections / progressive training)
            self.to_rgbs.append(ToRGB(out_ch, out_channels, style_dim))
            
            in_ch = out_ch
        
        self.num_layers = 1 + len(self.resolutions) * 2  # 1 initial + 2 per resolution
    
    def forward(
        self,
        w: torch.Tensor,
        noise: Optional[list] = None,
        return_latents: bool = False
    ) -> torch.Tensor:
        batch_size = w.shape[0]
        
        x = self.const.expand(batch_size, -1, -1, -1)
        
        # initial style block at 4x4
        x = self.conv1(x, w, noise[0] if noise else None)
        
        noise_idx = 1
        
        image = None
        for i, (block_pair, to_rgb) in enumerate(zip(self.blocks, self.to_rgbs)):
            x = block_pair[0](x, w, noise[noise_idx] if noise else None)
            noise_idx += 1
            
            x = block_pair[1](x, w, noise[noise_idx] if noise else None)
            noise_idx += 1
            
            # convert to image (skip connection style)
            rgb = to_rgb(x, w)
            
            if image is None:
                image = rgb
            else:
                # upsample previous and add
                image = F.interpolate(image, scale_factor=2, mode='bilinear', align_corners=False)
                image = image + rgb
        
        # final activation (sigmoid for [0, 1] range)
        image = torch.sigmoid(image)
        
        if return_latents:
            return image, x
        return image
    
    def get_noise(self, batch_size: int, device: torch.device) -> list:
        """Generate noise tensors for all layers."""
        noises = []
        
        # noise for 4x4
        noises.append(torch.randn(batch_size, 1, 4, 4, device=device))
        
        # noise for each resolution
        for res in self.resolutions:
            for _ in range(2):  # Two blocks per resolution
                noises.append(torch.randn(batch_size, 1, res, res, device=device))
        
        return noises


# simple Alternative Decoder (for testing)

class SimpleImageDecoder(nn.Module):
    """Simpler image decoder without full StyleGAN complexity."""
    
    def __init__(
        self, 
        style_dim: int = 256, 
        out_channels: int = 1, 
        base_channels: int = 256,
        img_resolution: int = 256
    ):
        super().__init__()
        
        assert img_resolution >= 8 and (img_resolution & (img_resolution - 1)) == 0, \
            f"img_resolution must be a power of 2 >= 8, got {img_resolution}"
        
        self.style_dim = style_dim
        self.img_resolution = img_resolution
        
        self.fc = nn.Linear(style_dim, base_channels * 4 * 4)
        
        # calculate number of upsampling blocks needed: 4 -> img_resolution
        num_blocks = int(math.log2(img_resolution)) - 2  # e.g., 128 = 2^7, 7-2=5 blocks
        
        self.blocks = nn.ModuleList()
        in_ch = base_channels
        for i in range(num_blocks):
            # halve channels every 2 blocks after the first 2
            if i >= 2:
                out_ch = max(in_ch // 2, 16)
            else:
                out_ch = in_ch
            self.blocks.append(self._make_block(in_ch, out_ch))
            in_ch = out_ch
        
        self.final_channels = in_ch
        
        self.final = nn.Conv2d(in_ch, out_channels, 3, padding=1)
    
    def _make_block(self, in_ch: int, out_ch: int):
        return nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.GroupNorm(min(32, out_ch), out_ch),
            nn.LeakyReLU(0.2),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.GroupNorm(min(32, out_ch), out_ch),
            nn.LeakyReLU(0.2)
        )
    
    def forward(self, w: torch.Tensor) -> torch.Tensor:
        batch_size = w.shape[0]
        
        x = self.fc(w)
        x = x.view(batch_size, -1, 4, 4)
        
        for block in self.blocks:
            x = block(x)
        
        x = self.final(x)
        x = torch.sigmoid(x)
        
        return x
