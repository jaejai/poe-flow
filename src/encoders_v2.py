"""Encoders and mapping network."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


# StyleGAN Building Blocks (for MappingNetwork)

class PixelNorm(nn.Module):
    """Pixel normalization from StyleGAN."""
    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x / torch.sqrt(torch.mean(x ** 2, dim=1, keepdim=True) + self.eps)


class EqualLinear(nn.Module):
    """Linear layer with equalized learning rate from StyleGAN."""
    def __init__(self, in_dim: int, out_dim: int, lr_mul: float = 1.0, bias_init: float = 0.0):
        super().__init__()
        
        # divide by lr_mul to compensate for runtime multiplication
        self.weight = nn.Parameter(torch.randn(out_dim, in_dim) / lr_mul)
        self.bias = nn.Parameter(torch.full((out_dim,), bias_init))
        
        self.scale = (1 / math.sqrt(in_dim)) * lr_mul
        self.lr_mul = lr_mul
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight * self.scale, self.bias * self.lr_mul)


# MLP Encoder for Tabular Data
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

class MLPEncoder_large(nn.Module):
    """ResNet-style MLP encoder for tabular data."""
    
    def __init__(
        self,
        input_dim: int,
        latent_dim: int = 256,
        hidden_dims: list = None,
        dropout: float = 0.1
    ):
        super().__init__()
        
        if hidden_dims is None:
            hidden_dims = [256, 256, 256]
        
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        
        self.blocks = nn.ModuleList()
        in_dim = input_dim
        for h_dim in hidden_dims:
            self.blocks.append(TabularResBlock(in_dim, h_dim, dropout=dropout))
            in_dim = h_dim
        
        self.fc_mu = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_logvar = nn.Linear(hidden_dims[-1], latent_dim)
        
        nn.init.zeros_(self.fc_logvar.weight)
        nn.init.constant_(self.fc_logvar.bias, 0.0)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = x
        for block in self.blocks:
            h = block(h)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        # clamp logvar to [-4, 2] to cap precision at ~55
        # this is modified to give smooth var
        logvar = 10.0 * torch.tanh(logvar / 10.0) #torch.clamp(logvar, -4.0, 2.0)
        return mu, logvar
            
class MLPEncoder(nn.Module):
    """Simple MLP encoder for tabular data."""
    
    def __init__(
        self,
        input_dim: int,
        latent_dim: int = 256,
        hidden_dims: list = None,
        dropout: float = 0.1
    ):
        super().__init__()
        
        if hidden_dims is None:
            hidden_dims = [256, 256, 256]
        
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        
        layers = []
        in_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.LayerNorm(h_dim),
                nn.SiLU(),
                nn.Dropout(dropout)
            ])
            in_dim = h_dim
        
        self.encoder = nn.Sequential(*layers)
        
        self.fc_mu = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_logvar = nn.Linear(hidden_dims[-1], latent_dim)
        
        nn.init.zeros_(self.fc_logvar.weight)
        nn.init.constant_(self.fc_logvar.bias, 0.0)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        # clamp logvar to [-4, 2] to cap precision at ~55 (was [-10, 2] allowing precision up to 22026)
        # this is modified to give smooth var
        logvar = 10.0 * torch.tanh(logvar / 10.0) #torch.clamp(logvar, -4.0, 2.0)
        return mu, logvar


class CompositionEncoder(nn.Module):
    """Encoder for alloy composition (9 elements)."""
    
    def __init__(self, latent_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.encoder = MLPEncoder(
            input_dim=9,
            latent_dim=latent_dim,
            hidden_dims=[128, 256, 256],
            dropout=dropout
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.encoder(x)


class MechanicalEncoder(nn.Module):
    """Encoder for mechanical properties (yield strength, UTS, elongation)."""
    
    def __init__(self, latent_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.encoder = MLPEncoder(
            input_dim=3,
            latent_dim=latent_dim,
            hidden_dims=[64, 128, 256],
            dropout=dropout
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.encoder(x)


class ConditionEncoder(nn.Module):
    """Encoder for test conditions (magnification, test_temp_C)."""
    
    def __init__(self, latent_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.encoder = MLPEncoder(
            input_dim=2,  # [log10(magnification), test_temp_C]
            latent_dim=latent_dim,
            hidden_dims=[64, 128, 256],
            dropout=dropout
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.encoder(x)


# CNN Encoder for Images

class ResidualBlock(nn.Module):
    """Residual block with optional downsampling."""
    
    def __init__(self, in_channels: int, out_channels: int, downsample: bool = False):
        super().__init__()
        
        stride = 2 if downsample else 1
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(min(32, out_channels), out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, stride=1, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(min(32, out_channels), out_channels)
        self.act = nn.LeakyReLU(0.2, inplace=True)
        
        if downsample or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.GroupNorm(min(32, out_channels), out_channels)
            )
        else:
            self.skip = nn.Identity()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.skip(x)
        out = self.act(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        out = self.act(out + identity)
        return out


class ImageEncoder(nn.Module):
    """ResNet-based encoder for SEM images."""
    
    def __init__(
        self, 
        in_channels: int = 1, 
        latent_dim: int = 256, 
        base_channels: int = 32,
        img_resolution: int = 256
    ):
        super().__init__()
        
        assert img_resolution >= 32 and (img_resolution & (img_resolution - 1)) == 0, \
            f"img_resolution must be a power of 2 >= 32, got {img_resolution}"
        
        self.latent_dim = latent_dim
        self.img_resolution = img_resolution
        
        # stem does stride 2, then we want to end up at 4x4
        # for 256: 256 -> 128 (stem) -> 64 -> 32 -> 16 -> 8 -> 4 (5 stages)
        # for 128: 128 -> 64 (stem) -> 32 -> 16 -> 8 -> 4 (4 stages)
        # for 64: 64 -> 32 (stem) -> 16 -> 8 -> 4 (3 stages)
        after_stem = img_resolution // 2
        num_stages = int(math.log2(after_stem)) - 2  # End at 4x4
        num_stages = max(num_stages, 2)  # At least 2 stages
        
        self.num_stages = num_stages
        
        max_channels = 256
        ch = [base_channels]
        for i in range(num_stages):
            next_ch = min(ch[-1] * 2, max_channels)
            ch.append(next_ch)
        
        self.channel_list = ch
        
        # stem: initial convolution with stride 2
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, ch[0], 7, stride=2, padding=3, bias=False),
            nn.GroupNorm(min(32, ch[0]), ch[0]),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        self.blocks = nn.ModuleList()
        for i in range(num_stages):
            in_ch = ch[i]
            out_ch = ch[i + 1]
            self.blocks.append(ResidualBlock(in_ch, out_ch, downsample=True))
            self.blocks.append(ResidualBlock(out_ch, out_ch, downsample=False))
        
        final_ch = ch[-1]
        self.fc_mu = nn.Linear(final_ch, latent_dim)
        self.fc_logvar = nn.Linear(final_ch, latent_dim)
        
        nn.init.zeros_(self.fc_logvar.weight)
        nn.init.constant_(self.fc_logvar.bias, -2.0)
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
            elif isinstance(m, nn.GroupNorm):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.stem(x)
        for block in self.blocks:
            h = block(h)
        h = h.mean(dim=[2, 3])
        mu = self.fc_mu(h)
        # clamp logvar to [-4, 2] to cap precision at ~55 (was [-10, 2] allowing precision up to 22026)
        # this is modified to give smooth var
        logvar = 10.0 * torch.tanh(self.fc_logvar(h) / 10.0)  #torch.clamp(self.fc_logvar(h), -4.0, 2.0)
        
        return mu, logvar


# mapping Network (z -> w)

class MappingNetwork(nn.Module):
    """StyleGAN-style mapping network."""
    
    def __init__(
        self,
        latent_dim: int = 256,
        style_dim: int = 256,
        num_layers: int = 6,
        lr_multiplier: float = 0.01
    ):
        super().__init__()
        
        self.latent_dim = latent_dim
        self.style_dim = style_dim
        
        self.pixel_norm = PixelNorm()
        
        self.linears = nn.ModuleList()
        for i in range(num_layers):
            in_dim = latent_dim if i == 0 else style_dim
            self.linears.append(EqualLinear(in_dim, style_dim, lr_mul=lr_multiplier))
        
        self.activation_gain = math.sqrt(2)
    
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        w = self.pixel_norm(z)
        for linear in self.linears:
            w = linear(w)
            w = F.leaky_relu(w, 0.2)
            w = w * self.activation_gain
        return w
