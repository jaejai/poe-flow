"""Training utilities."""

import os
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from datetime import datetime
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import _LRScheduler
import matplotlib.pyplot as plt


class EMA:
    """Exponential Moving Average for model parameters."""
    
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
    
    @torch.no_grad()
    def update(self):
        """Update shadow weights with current model weights."""
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name] = (
                    self.decay * self.shadow[name] +
                    (1 - self.decay) * param.data
                )
    
    def apply_shadow(self):
        """Apply shadow weights to model (for inference)."""
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name]
    
    def restore(self):
        """Restore original weights from backup."""
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data = self.backup[name]
        self.backup = {}
    
    def state_dict(self) -> Dict:
        return {'shadow': self.shadow, 'decay': self.decay}
    
    def load_state_dict(self, state_dict: Dict):
        self.shadow = state_dict['shadow']
        self.decay = state_dict['decay']


def accumulate(model_ema: nn.Module, model: nn.Module, decay: float = 0.999):
    """Update EMA model weights."""
    with torch.no_grad():
        param_ema = dict(model_ema.named_parameters())
        param = dict(model.named_parameters())
        
        for key in param_ema.keys():
            param_ema[key].data.mul_(decay).add_(param[key].data, alpha=1 - decay)


class WarmupCosineScheduler(_LRScheduler):
    """Cosine annealing with linear warmup."""
    
    def __init__(
        self,
        optimizer,
        warmup_steps: int,
        total_steps: int,
        min_lr: float = 1e-6,
        last_epoch: int = -1
    ):
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)
    
    def get_lr(self):
        if self.last_epoch < self.warmup_steps:
            alpha = self.last_epoch / self.warmup_steps
            return [base_lr * alpha for base_lr in self.base_lrs]
        else:
            progress = (self.last_epoch - self.warmup_steps) / (self.total_steps - self.warmup_steps)
            progress = min(progress, 1.0)
            alpha = 0.5 * (1 + math.cos(math.pi * progress))
            return [
                self.min_lr + (base_lr - self.min_lr) * alpha
                for base_lr in self.base_lrs
            ]


class CheckpointManager:
    """Manages saving and loading checkpoints."""
    
    def __init__(self, save_dir: str, max_checkpoints: int = 5):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.max_checkpoints = max_checkpoints
        self.checkpoints = []
    
    def save(
        self,
        generator: nn.Module,
        discriminator: nn.Module,
        g_optimizer: torch.optim.Optimizer,
        d_optimizer: torch.optim.Optimizer,
        epoch: int,
        step: int,
        metrics: Dict,
        ema: Optional[EMA] = None,
        g_scheduler=None,
        d_scheduler=None,
        **kwargs
    ) -> str:
        checkpoint = {
            'epoch': epoch,
            'step': step,
            'generator_state_dict': generator.state_dict(),
            'discriminator_state_dict': discriminator.state_dict(),
            'g_optimizer_state_dict': g_optimizer.state_dict(),
            'd_optimizer_state_dict': d_optimizer.state_dict(),
            'metrics': metrics,
            'timestamp': datetime.now().isoformat(),
        }
        
        if ema is not None:
            checkpoint['ema_state_dict'] = ema.state_dict()
        
        if g_scheduler is not None:
            checkpoint['g_scheduler_state_dict'] = g_scheduler.state_dict()
        
        if d_scheduler is not None:
            checkpoint['d_scheduler_state_dict'] = d_scheduler.state_dict()
        
        checkpoint.update(kwargs)
        
        #filename = f"checkpoint_epoch{epoch:04d}_step{step:06d}.pt"
        filename = f"poegan_checkpoint_epoch{epoch:04d}_step{step:06d}.pt"
        filepath = self.save_dir / filename
        torch.save(checkpoint, filepath)
        
        self.checkpoints.append(filepath)
        
        while len(self.checkpoints) > self.max_checkpoints:
            old_checkpoint = self.checkpoints.pop(0)
            if old_checkpoint.exists():
                old_checkpoint.unlink()
        
        print(f"Saved checkpoint: {filepath}")
        return str(filepath)
    
    def save_best(self, checkpoint_path: str):
        """Copy checkpoint as best model."""
        import shutil
        best_path = self.save_dir / "best_model.pt"
        shutil.copy(checkpoint_path, best_path)
        print(f"Saved best model: {best_path}")
    
    def load(
        self,
        checkpoint_path: str,
        generator: nn.Module,
        discriminator: nn.Module,
        g_optimizer: Optional[torch.optim.Optimizer] = None,
        d_optimizer: Optional[torch.optim.Optimizer] = None,
        ema: Optional[EMA] = None,
        g_scheduler=None,
        d_scheduler=None,
        device: torch.device = torch.device('cpu')
    ) -> Dict:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        generator.load_state_dict(checkpoint['generator_state_dict'])
        discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
        
        if g_optimizer is not None and 'g_optimizer_state_dict' in checkpoint:
            g_optimizer.load_state_dict(checkpoint['g_optimizer_state_dict'])
        
        if d_optimizer is not None and 'd_optimizer_state_dict' in checkpoint:
            d_optimizer.load_state_dict(checkpoint['d_optimizer_state_dict'])
        
        if ema is not None and 'ema_state_dict' in checkpoint:
            ema.load_state_dict(checkpoint['ema_state_dict'])
        
        if g_scheduler is not None and 'g_scheduler_state_dict' in checkpoint:
            g_scheduler.load_state_dict(checkpoint['g_scheduler_state_dict'])
        
        if d_scheduler is not None and 'd_scheduler_state_dict' in checkpoint:
            d_scheduler.load_state_dict(checkpoint['d_scheduler_state_dict'])
        
        print(f"Loaded checkpoint from epoch {checkpoint['epoch']}, step {checkpoint['step']}")
        return checkpoint
    
    def get_latest(self) -> Optional[str]:
        """Get path to latest checkpoint."""
        checkpoints = sorted(self.save_dir.glob("checkpoint_*.pt"))
        if checkpoints:
            return str(checkpoints[-1])
        return None


class MetricsLogger:
    """Log and track training metrics."""
    
    def __init__(self, log_dir: Optional[str] = None):
        self.metrics = defaultdict(list)
        self.log_dir = Path(log_dir) if log_dir else None
        
        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
    
    def log(self, metrics_dict: Dict, step: int):
        """Log metrics for a step."""
        for key, value in metrics_dict.items():
            self.metrics[key].append((step, value))
    
    def get(self, key: str) -> List[Tuple[int, float]]:
        """Get history for a metric."""
        return self.metrics[key]
    
    def get_recent(self, key: str, n: int = 100) -> float:
        """Get average of recent n values."""
        values = [v for _, v in self.metrics[key][-n:]]
        return np.mean(values) if values else 0.0
    
    def save(self, filename: str = "metrics.json"):
        """Save metrics to file."""
        if self.log_dir:
            filepath = self.log_dir / filename
            data = {k: list(v) for k, v in self.metrics.items()}
            with open(filepath, 'w') as f:
                json.dump(data, f)
    
    def plot(
        self,
        keys: Optional[List[str]] = None,
        figsize: Tuple[int, int] = (12, 4),
        save_path: Optional[str] = None
    ):
        if keys is None:
            keys = list(self.metrics.keys())
        
        n_plots = len(keys)
        fig, axes = plt.subplots(1, n_plots, figsize=(figsize[0] * n_plots // 3, figsize[1]))
        
        if n_plots == 1:
            axes = [axes]
        
        for ax, key in zip(axes, keys):
            data = self.metrics[key]
            if data:
                steps, values = zip(*data)
                ax.plot(steps, values, alpha=0.7)
                ax.set_title(key)
                ax.set_xlabel('Step')
                ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig


def visualize_samples(
    images: torch.Tensor,
    nrow: int = 4,
    title: str = "",
    figsize: Tuple[int, int] = (12, 12),
    save_path: Optional[str] = None
) -> plt.Figure:
    """Visualize a batch of images in a grid."""
    images = images.detach().cpu()
    
    if images.shape[1] == 1:
        images = images.squeeze(1)
    
    n_images = min(images.shape[0], nrow * nrow)
    ncol = nrow
    nrow_actual = (n_images + ncol - 1) // ncol
    
    fig, axes = plt.subplots(nrow_actual, ncol, figsize=figsize)
    axes = np.array(axes).flatten()
    
    for i in range(len(axes)):
        ax = axes[i]
        ax.axis('off')
        
        if i < n_images:
            img = images[i].numpy()
            ax.imshow(img, cmap='gray', vmin=0, vmax=1)
    
    if title:
        fig.suptitle(title, fontsize=14)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def visualize_interpolation(
    images: torch.Tensor,
    figsize: Tuple[int, int] = (16, 2),
    title: str = "Latent Interpolation",
    save_path: Optional[str] = None
) -> plt.Figure:
    """Visualize interpolation results in a row."""
    images = images.detach().cpu()
    
    if images.shape[1] == 1:
        images = images.squeeze(1)
    
    n_images = images.shape[0]
    
    fig, axes = plt.subplots(1, n_images, figsize=figsize)
    
    for i, ax in enumerate(axes):
        ax.imshow(images[i].numpy(), cmap='gray', vmin=0, vmax=1)
        ax.axis('off')
    
    fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def visualize_training_progress(
    real_images: torch.Tensor,
    fake_images: torch.Tensor,
    epoch: int,
    figsize: Tuple[int, int] = (12, 6),
    save_path: Optional[str] = None
) -> plt.Figure:
    """Compare real and generated images side by side."""
    real = real_images.detach().cpu()
    fake = fake_images.detach().cpu()
    
    if real.shape[1] == 1:
        real = real.squeeze(1)
        fake = fake.squeeze(1)
    
    n_show = min(4, real.shape[0])
    
    fig, axes = plt.subplots(2, n_show, figsize=figsize)
    
    for i in range(n_show):
        axes[0, i].imshow(real[i].numpy(), cmap='gray', vmin=0, vmax=1)
        axes[0, i].axis('off')
        if i == 0:
            axes[0, i].set_title('Real', fontsize=12)
        
        axes[1, i].imshow(fake[i].numpy(), cmap='gray', vmin=0, vmax=1)
        axes[1, i].axis('off')
        if i == 0:
            axes[1, i].set_title('Generated', fontsize=12)
    
    fig.suptitle(f'Epoch {epoch}', fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def compute_mse(pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None) -> float:
    """Compute MSE with optional masking."""
    if mask is not None:
        pred = pred[mask]
        target = target[mask]
    
    if pred.numel() == 0:
        return 0.0
    
    return F.mse_loss(pred, target).item()


def compute_mae(pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None) -> float:
    """Compute MAE with optional masking."""
    if mask is not None:
        pred = pred[mask]
        target = target[mask]
    
    if pred.numel() == 0:
        return 0.0
    
    return F.l1_loss(pred, target).item()


def compute_r2(pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None) -> float:
    """Compute R^2 score with optional masking."""
    if mask is not None:
        pred = pred[mask]
        target = target[mask]
    
    if pred.numel() == 0:
        return 0.0
    
    ss_res = ((target - pred) ** 2).sum()
    ss_tot = ((target - target.mean()) ** 2).sum()
    
    if ss_tot == 0:
        return 0.0
    
    return 1 - (ss_res / ss_tot).item()


class InceptionStatistics:
    """Compute Inception-based statistics for FID calculation."""
    
    def __init__(self, device: torch.device = torch.device('cpu')):
        self.device = device
        self.real_features = []
        self.fake_features = []
    
    def reset(self):
        self.real_features = []
        self.fake_features = []
    
    @staticmethod
    def compute_fid(mu1: np.ndarray, sigma1: np.ndarray, 
                   mu2: np.ndarray, sigma2: np.ndarray, eps: float = 1e-6) -> float:
        """Compute Fréchet Inception Distance."""
        diff = mu1 - mu2
        
        # product might be almost singular
        from scipy import linalg
        
        covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
        
        if not np.isfinite(covmean).all():
            offset = np.eye(sigma1.shape[0]) * eps
            covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
        
        # numerical error might give slight imaginary component
        if np.iscomplexobj(covmean):
            if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
                m = np.max(np.abs(covmean.imag))
                raise ValueError(f"Imaginary component {m}")
            covmean = covmean.real
        
        tr_covmean = np.trace(covmean)
        
        return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean)


def requires_grad(model: nn.Module, flag: bool = True):
    """Set requires_grad for all model parameters."""
    for param in model.parameters():
        param.requires_grad = flag


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_device() -> torch.device:
    """Get best available device."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')


def seed_everything(seed: int = 42):
    """Set random seeds for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def format_time(seconds: float) -> str:
    """Format seconds to human readable string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        return f"{seconds/60:.1f}m"
    else:
        return f"{seconds/3600:.1f}h"


@torch.no_grad()
def chunked_forward(model, device, chunk=16, **fields):
    """Run model(**fields) in mini-batches to bound peak GPU memory (for eval on large sets, so a whole-set forward through the StyleGAN2 synthesis doesn't OOM)."""
    tensors = {k: v for k, v in fields.items() if torch.is_tensor(v)}
    others = {k: v for k, v in fields.items() if v is not None and not torch.is_tensor(v)}
    N = next(iter(tensors.values())).shape[0]
    acc = {}
    for s in range(0, N, chunk):
        kw = {k: v[s:s + chunk].to(device) for k, v in tensors.items()}
        kw.update(others)
        out = model(**kw)
        for k, v in out.items():
            if torch.is_tensor(v):
                acc.setdefault(k, []).append(v.detach().to("cpu"))
        del out
    return {k: torch.cat(vs, dim=0) for k, vs in acc.items()}
