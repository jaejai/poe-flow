"""Product-of-experts fusion."""

import torch
import torch.nn as nn
from typing import List, Tuple, Optional


class ProductOfExperts(nn.Module):
    """Product of Experts fusion for 1D Gaussian distributions."""
    
    def __init__(self, latent_dim: int = 256, prior_var: float = 1.0):
        super().__init__()
        self.latent_dim = latent_dim
        self.prior_var = prior_var
        self.prior_logvar = torch.log(torch.tensor(prior_var))
    
    def forward(
        self,
        gaussians: List[Tuple[torch.Tensor, torch.Tensor]],
        eps: float = 1e-8
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if len(gaussians) == 0:
            # no modalities present - return prior
            # need to infer batch size from somewhere, use default
            raise ValueError("At least provide batch_size for empty gaussians")
        
        batch_size = gaussians[0][0].shape[0]
        device = gaussians[0][0].device
        dtype = gaussians[0][0].dtype
        
        # initialize with prior: mu=0, sigma^2=prior_var
        # precision = 1/sigma^2 = 1/prior_var
        prior_precision = 1.0 / self.prior_var
        
        precision = torch.full(
            (batch_size, self.latent_dim), 
            prior_precision, 
            device=device, 
            dtype=dtype
        )
        
        # weighted mean accumulator: sum(mu_i * precision_i)
        # prior contribution: 0 * prior_precision = 0
        weighted_mean = torch.zeros(
            (batch_size, self.latent_dim), 
            device=device, 
            dtype=dtype
        )
        
        for mu, logvar in gaussians:
            # convert logvar to precision: 1/sigma^2 = exp(-logvar)
            var = torch.exp(logvar) + eps
            prec = 1.0 / var
            
            precision = precision + prec
            
            weighted_mean = weighted_mean + mu * prec
        
        # sigma^2_fused = 1 / precision_total
        var_fused = 1.0 / (precision + eps)
        logvar_fused = torch.log(var_fused + eps)
        
        # mu_fused = weighted_mean / precision_total
        mu_fused = weighted_mean / (precision + eps)
        
        return mu_fused, logvar_fused
    
    def forward_with_batch(
        self,
        gaussians: List[Tuple[torch.Tensor, torch.Tensor]],
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
        eps: float = 1e-8
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fuse Gaussians with explicit batch size (for empty list case)."""
        if len(gaussians) == 0:
            mu_fused = torch.zeros(batch_size, self.latent_dim, device=device, dtype=dtype)
            logvar_fused = torch.full(
                (batch_size, self.latent_dim), 
                self.prior_logvar.item(), 
                device=device, 
                dtype=dtype
            )
            return mu_fused, logvar_fused
        
        return self.forward(gaussians, eps)


def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """Reparameterization trick for VAE."""
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + std * eps


class PoEFusion(nn.Module):
    """PoE fusion with reparameterization."""
    
    def __init__(self, latent_dim: int = 256, prior_var: float = 1.0):
        super().__init__()
        self.poe = ProductOfExperts(latent_dim=latent_dim, prior_var=prior_var)
        self.latent_dim = latent_dim
    
    def forward(
        self,
        gaussians: List[Tuple[torch.Tensor, torch.Tensor]],
        sample: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.poe(gaussians)
        
        if sample:
            z = reparameterize(mu, logvar)
        else:
            z = mu
        
        return z, mu, logvar
    
    def forward_with_batch(
        self,
        gaussians: List[Tuple[torch.Tensor, torch.Tensor]],
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
        sample: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fuse with explicit batch info (handles empty gaussians)."""
        mu, logvar = self.poe.forward_with_batch(
            gaussians, batch_size, device, dtype
        )
        
        if sample:
            z = reparameterize(mu, logvar)
        else:
            z = mu
        
        return z, mu, logvar
