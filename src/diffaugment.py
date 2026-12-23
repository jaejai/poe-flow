"""DiffAugment for grayscale SEM images."""

import torch
import torch.nn.functional as F


def DiffAugment(x: torch.Tensor, policy: str = 'color,translation,cutout') -> torch.Tensor:
    if policy == '' or policy is None:
        return x
    
    for p in policy.split(','):
        p = p.strip()
        if p == 'color':
            x = rand_brightness(x)
            x = rand_contrast(x)
        elif p == 'translation':
            x = rand_translation(x)
        elif p == 'cutout':
            x = rand_cutout(x)
        elif p == 'flip':
            x = rand_flip(x)
        elif p == 'rotate90':
            x = rand_rotate90(x)
        elif p == 'noise':
            x = rand_noise(x)
    
    return x


# photometric Augmentations ("color" for grayscale)

def rand_brightness(x: torch.Tensor, scale: float = 0.15) -> torch.Tensor:
    # random factor per image: [-scale, +scale]
    factor = (torch.rand(x.size(0), 1, 1, 1, dtype=x.dtype, device=x.device) - 0.5) * 2 * scale
    return torch.clamp(x + factor, 0.0, 1.0)


def rand_contrast(x: torch.Tensor, low: float = 0.8, high: float = 1.2) -> torch.Tensor:
    # per-image mean (preserve average brightness)
    mean = x.mean(dim=[2, 3], keepdim=True)
    # random contrast factor per image
    factor = torch.rand(x.size(0), 1, 1, 1, dtype=x.dtype, device=x.device) * (high - low) + low
    return torch.clamp((x - mean) * factor + mean, 0.0, 1.0)


def rand_noise(x: torch.Tensor, std: float = 0.05) -> torch.Tensor:
    noise = torch.randn_like(x) * std
    return torch.clamp(x + noise, 0.0, 1.0)


# geometric Augmentations (Safe for SEM)

def rand_translation(x: torch.Tensor, ratio: float = 0.125) -> torch.Tensor:
    """Random translation with wrap-around."""
    batch_size, channels, height, width = x.shape
    
    shift_x = int(width * ratio + 0.5)
    shift_y = int(height * ratio + 0.5)
    
    # random translation per image
    tx = torch.randint(-shift_x, shift_x + 1, (batch_size,), device=x.device)
    ty = torch.randint(-shift_y, shift_y + 1, (batch_size,), device=x.device)
    
    x_out = x.clone()
    for i in range(batch_size):
        x_out[i] = torch.roll(x[i], shifts=(ty[i].item(), tx[i].item()), dims=(1, 2))
    
    return x_out


def rand_flip(x: torch.Tensor) -> torch.Tensor:
    """Random horizontal and vertical flips."""
    batch_size = x.size(0)
    
    # random flip decisions per image
    flip_h = torch.rand(batch_size, device=x.device) < 0.5
    flip_v = torch.rand(batch_size, device=x.device) < 0.5
    
    x_out = x.clone()
    
    for i in range(batch_size):
        if flip_h[i]:
            x_out[i] = torch.flip(x_out[i], dims=[2])  # Horizontal flip
        if flip_v[i]:
            x_out[i] = torch.flip(x_out[i], dims=[1])  # Vertical flip
    
    return x_out


def rand_rotate90(x: torch.Tensor) -> torch.Tensor:
    """Random 90-degree rotations (0 deg, 90 deg, 180 deg, 270 deg)."""
    batch_size = x.size(0)
    
    # random rotation: 0, 1, 2, or 3 times 90 deg
    k = torch.randint(0, 4, (batch_size,), device=x.device)
    
    x_out = x.clone()
    
    for i in range(batch_size):
        if k[i] > 0:
            x_out[i] = torch.rot90(x[i], k=k[i].item(), dims=[1, 2])
    
    return x_out


# Cutout (Regularization)

def rand_cutout(x: torch.Tensor, ratio: float = 0.4) -> torch.Tensor:
    """Random rectangular cutout filled with mean value."""
    batch_size, channels, height, width = x.shape
    
    cutout_h = int(height * ratio + 0.5)
    cutout_w = int(width * ratio + 0.5)
    
    # random position per image
    offset_x = torch.randint(0, width - cutout_w + 1, (batch_size,), device=x.device)
    offset_y = torch.randint(0, height - cutout_h + 1, (batch_size,), device=x.device)
    
    # clone to avoid modifying input
    x_out = x.clone()
    
    for i in range(batch_size):
        mean_val = x[i].mean()
        x_out[i, :, offset_y[i]:offset_y[i]+cutout_h, offset_x[i]:offset_x[i]+cutout_w] = mean_val
    
    return x_out


# adaptive Discriminator Augmentation (ADA) - Optional

class AdaptiveAugment:
    """Adaptive augmentation probability based on discriminator overfitting."""
    
    def __init__(
        self,
        policy: str = 'color,translation,cutout',
        target: float = 0.6,      # Target D(real) probability (sigmoid)
        speed: float = 0.0005,    # Adjustment speed
        p_init: float = 0.0,      # Initial probability
        p_max: float = 0.85       # Maximum probability
    ):
        self.policy = policy
        self.target = target
        self.speed = speed
        self.p = p_init
        self.p_max = p_max
    
    def update(self, d_real_logit: torch.Tensor):
        """Update probability based on D(real) output."""
        d_real_prob = torch.sigmoid(d_real_logit).mean().item()
        adjust = (d_real_prob - self.target) * self.speed
        self.p = min(max(self.p + adjust, 0.0), self.p_max)
    
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.p > 0 and torch.rand(1).item() < self.p:
            return DiffAugment(x, self.policy)
        return x
    
    def get_p(self) -> float:
        return self.p
