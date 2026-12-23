"""Loss functions."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


def generator_loss_nonsaturating(d_fake: torch.Tensor) -> torch.Tensor:
    """Non-saturating logistic loss for generator."""
    return F.softplus(-d_fake).mean()


def discriminator_loss_logistic(
    d_real: torch.Tensor,
    d_fake: torch.Tensor
) -> torch.Tensor:
    """Logistic loss for discriminator."""
    loss_real = F.softplus(-d_real).mean()
    loss_fake = F.softplus(d_fake).mean()
    return loss_real + loss_fake


def r1_penalty(
    d_real: torch.Tensor,
    real_images: torch.Tensor
) -> torch.Tensor:
    """R1 gradient penalty on real images."""
    grad_real = torch.autograd.grad(
        outputs=d_real.sum(),
        inputs=real_images,
        create_graph=True,
        retain_graph=True
    )[0]
    
    # ||gradD(real)||^2 averaged over batch
    grad_penalty = grad_real.pow(2).reshape(grad_real.shape[0], -1).sum(1).mean()
    
    return grad_penalty


def path_length_regularization(
    fake_images: torch.Tensor,
    w: torch.Tensor,
    mean_path_length: torch.Tensor,
    decay: float = 0.01,
    img_mask: torch.Tensor = None # Fpr imageless data, only compute PLR on samples with images
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Path length regularization for smooth latent space."""
    # random noise for computing Jacobian-vector product
    noise = torch.randn_like(fake_images) / math.sqrt(
        fake_images.shape[2] * fake_images.shape[3]
    )
    
    # compute gradient of (fake_images * noise).sum() w.r.t. w
    # this gives J_w^T * noise, which has the same norm as J_w * noise
    grad = torch.autograd.grad(
        outputs=(fake_images * noise).sum(),
        inputs=w,
        create_graph=True,
        retain_graph=True
    )[0]
    
    # path lengths: ||J_w * noise|| for each sample
    path_lengths = torch.sqrt(grad.pow(2).sum(1) + 1e-8)

    # if img_mask is provided, only consider path lengths for samples with images
    if img_mask is not None:
        path_lengths = path_lengths[img_mask]

    mean_path_new = mean_path_length + decay * (path_lengths.mean() - mean_path_length)
    
    # penalty: deviation from mean
    path_penalty = (path_lengths - mean_path_new).pow(2).mean()
    
    return path_penalty, mean_path_new.detach()


def tabular_mse_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """MSE loss for tabular data with optional masking."""
    if mask is None:
        return F.mse_loss(pred, target)
    
    if mask.sum() == 0:
        return torch.tensor(0.0, device=pred.device)
    
    pred_masked = pred[mask]
    target_masked = target[mask]
    
    return F.mse_loss(pred_masked, target_masked)


def kl_divergence(
    mu: torch.Tensor,
    logvar: torch.Tensor,
    reduction: str = 'mean'
) -> torch.Tensor:
    """KL divergence from N(mu, sigma) to N(0, 1)."""
    kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
    
    if reduction == 'none':
        return kl
    elif reduction == 'sum':
        return kl.sum()
    else:  # mean
        return kl.mean()


def kl_divergence_two_gaussians(
    mu1: torch.Tensor,
    logvar1: torch.Tensor,
    mu2: torch.Tensor,
    logvar2: torch.Tensor
) -> torch.Tensor:
    """KL divergence between two Gaussians"""
    var1 = logvar1.exp()
    var2 = logvar2.exp()
    
    kl = 0.5 * (
        logvar2 - logvar1 +
        (var1 + (mu1 - mu2).pow(2)) / (var2 + 1e-8) - 1
    )
    
    return kl.mean()


def contrastive_alignment_loss(mu_a, mu_b, temperature=0.1):
    """InfoNCE contrastive loss between two sets of encodings."""
    mu_a = F.normalize(mu_a, dim=1)
    mu_b = F.normalize(mu_b, dim=1)
    
    logits = mu_a @ mu_b.T / temperature
    labels = torch.arange(mu_a.shape[0], device=mu_a.device)
    
    loss_ab = F.cross_entropy(logits, labels)
    loss_ba = F.cross_entropy(logits.T, labels)
    
    return (loss_ab + loss_ba) / 2

class PoEGANLoss(nn.Module):
    """Combined loss manager for PoE-GAN training."""
    
    def __init__(
        self,
        r1_gamma: float = 10.0,
        pl_weight: float = 2.0,
        lambda_comp: float = 1.0,
        lambda_mech: float = 1.0,
        lambda_cond: float = 1.0,
        lambda_kl: float = 0.001,
        lambda_kl_per_modality: float = 0.0,  # per-modality KL weight
        lambda_align: float = 0.0,             # latent mean alignment weight
        lambda_align_logvar: float = 0.0,      # latent logvar alignment weight
        lambda_img_recon: float = 0.0,         # image reconstruction weight
        lazy_reg_interval: int = 16
    ):
        super().__init__()
        
        self.r1_gamma = r1_gamma
        self.pl_weight = pl_weight
        self.lambda_comp = lambda_comp
        self.lambda_mech = lambda_mech
        self.lambda_cond = lambda_cond
        self.lambda_kl = lambda_kl
        self.lambda_kl_per_modality = lambda_kl_per_modality
        self.lambda_align = lambda_align
        self.lambda_align_logvar = lambda_align_logvar
        self.lambda_img_recon = lambda_img_recon
        self.lazy_reg_interval = lazy_reg_interval
        self.contrastive_temperature = 0.07  # temperature for contrastive alignment
        
        # running mean for path length regularization
        self.register_buffer('mean_path_length', torch.tensor(0.0))
        
        self.use_auxiliary_losses = False
    
    def set_phase(self, phase: int):
        self.use_auxiliary_losses = (phase >= 2)
    
    def generator_loss(
        self,
        d_fake: torch.Tensor,
        comp_pred: Optional[torch.Tensor] = None,
        comp_target: Optional[torch.Tensor] = None,
        comp_mask: Optional[torch.Tensor] = None,
        mech_pred: Optional[torch.Tensor] = None,
        mech_target: Optional[torch.Tensor] = None,
        mech_mask: Optional[torch.Tensor] = None,
        cond_pred: Optional[torch.Tensor] = None,
        cond_target: Optional[torch.Tensor] = None,
        cond_mask: Optional[torch.Tensor] = None,
        mu: Optional[torch.Tensor] = None,
        logvar: Optional[torch.Tensor] = None,
        fake_images: Optional[torch.Tensor] = None,
        w: Optional[torch.Tensor] = None,
        step: int = 0,
        # for per-modality KL and alignment
        modality_params: Optional[dict] = None,
        real_images: Optional[torch.Tensor] = None,
        img_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, dict]:
        loss_dict = {}
        
        g_loss = generator_loss_nonsaturating(d_fake)
        loss_dict['g_adv'] = g_loss.item()
        total_loss = g_loss
        
        # path length regularization (lazy)
        if fake_images is not None and w is not None and step % self.lazy_reg_interval == 0:
            pl_loss, self.mean_path_length = path_length_regularization(
                fake_images, w, self.mean_path_length, img_mask=img_mask
            ) # Only apply PLR to samples with images
            total_loss = total_loss + self.pl_weight * pl_loss
            loss_dict['g_pl'] = pl_loss.item()
        
        # auxiliary losses (phase 2+)
        if self.use_auxiliary_losses:
            if comp_pred is not None and comp_target is not None:
                comp_loss = tabular_mse_loss(comp_pred, comp_target, comp_mask)
                total_loss = total_loss + self.lambda_comp * comp_loss
                loss_dict['g_comp'] = comp_loss.item()
            
            if mech_pred is not None and mech_target is not None:
                mech_loss = tabular_mse_loss(mech_pred, mech_target, mech_mask)
                total_loss = total_loss + self.lambda_mech * mech_loss
                loss_dict['g_mech'] = mech_loss.item()
            
            if cond_pred is not None and cond_target is not None:
                cond_loss = tabular_mse_loss(cond_pred, cond_target, cond_mask)
                total_loss = total_loss + self.lambda_cond * cond_loss
                loss_dict['g_cond'] = cond_loss.item()
        
        # KL divergence on fused distribution
        if mu is not None and logvar is not None:
            kl_loss = kl_divergence(mu, logvar)
            total_loss = total_loss + self.lambda_kl * kl_loss
            loss_dict['g_kl'] = kl_loss.item()
        
        if self.lambda_kl_per_modality > 0 and modality_params is not None:
            kl_per_mod_total = 0.0
            for key in ['comp', 'mech', 'cond', 'img']:
                if key in modality_params:
                    mu_m, logvar_m, mask_m = modality_params[key]
                    # only compute KL for samples where this modality is present
                    if mask_m.any():
                        kl_m = kl_divergence(mu_m[mask_m], logvar_m[mask_m])
                        kl_per_mod_total = kl_per_mod_total + kl_m
                        loss_dict[f'g_kl_{key}'] = kl_m.item()
            
            total_loss = total_loss + self.lambda_kl_per_modality * kl_per_mod_total
            loss_dict['g_kl_per_mod'] = kl_per_mod_total.item() if isinstance(kl_per_mod_total, torch.Tensor) else kl_per_mod_total
        
        # latent alignment loss (align tabular encoders to image encoder)
        # aligns both mu (mean) and optionally logvar (precision)
        '''
        if (self.lambda_align > 0 or self.lambda_align_logvar > 0) and modality_params is not None and 'img' in modality_params:
            mu_img, logvar_img, mask_img = modality_params['img']
            align_mu_total = 0.0
            align_logvar_total = 0.0
            n_align = 0
            
            for key in ['comp', 'mech', 'cond']:
                if key in modality_params:
                    mu_tab, logvar_tab, mask_tab = modality_params[key]
                    # Align only where BOTH image and tabular are present
                    joint_mask = mask_img & mask_tab
                    if joint_mask.any():
                        n_align += 1
                        
                        # Mean alignment: tabular mu -> image mu
                        if self.lambda_align > 0:
                            align_mu = F.mse_loss(mu_tab[joint_mask], mu_img[joint_mask].detach())
                            align_mu_total = align_mu_total + align_mu
                            loss_dict[f'g_align_mu_{key}'] = align_mu.item()
                        
                        # Logvar alignment: tabular logvar -> image logvar
                        # This ensures tabular encoders don't have wildly different precision
                        if self.lambda_align_logvar > 0:
                            align_logvar = F.mse_loss(logvar_tab[joint_mask], logvar_img[joint_mask].detach())
                            align_logvar_total = align_logvar_total + align_logvar
                            loss_dict[f'g_align_logvar_{key}'] = align_logvar.item()
            
            if n_align > 0:
                if self.lambda_align > 0:
                    total_loss = total_loss + self.lambda_align * align_mu_total
                    loss_dict['g_align_mu'] = align_mu_total.item() if isinstance(align_mu_total, torch.Tensor) else align_mu_total
                
                if self.lambda_align_logvar > 0:
                    total_loss = total_loss + self.lambda_align_logvar * align_logvar_total
                    loss_dict['g_align_logvar'] = align_logvar_total.item() if isinstance(align_logvar_total, torch.Tensor) else align_logvar_total
        '''
        # contrastive alignment loss (align tabular encoders to image encoder)
        if self.lambda_align > 0 and modality_params is not None and 'img' in modality_params:
            mu_img, _, mask_img = modality_params['img']
            contrastive_total = 0.0
            n_contrastive = 0
            
            for key in ['comp', 'mech', 'cond']:
                if key in modality_params:
                    mu_tab, _, mask_tab = modality_params[key]
                    joint_mask = mask_img & mask_tab
                    if joint_mask.sum() > 1:
                        n_contrastive += 1
                        cl = contrastive_alignment_loss(
                            mu_tab[joint_mask],
                            mu_img[joint_mask],
                            temperature=self.contrastive_temperature
                        )
                        contrastive_total = contrastive_total + cl
                        loss_dict[f'g_contrastive_{key}'] = cl.item()
            
            if n_contrastive > 0:
                total_loss = total_loss + self.lambda_align * contrastive_total
                loss_dict['g_contrastive'] = contrastive_total.item() if isinstance(contrastive_total, torch.Tensor) else contrastive_total

        # image reconstruction loss (L1 between real and generated)
        if self.lambda_img_recon > 0 and real_images is not None and fake_images is not None:
            if img_mask is not None and img_mask.any():
                img_recon_loss = F.l1_loss(fake_images[img_mask], real_images[img_mask])
            else:
                img_recon_loss = F.l1_loss(fake_images, real_images)
            total_loss = total_loss + self.lambda_img_recon * img_recon_loss
            loss_dict['g_img_recon'] = img_recon_loss.item()
    
        loss_dict['g_total'] = total_loss.item()
        
        return total_loss, loss_dict
    
    def discriminator_loss(
        self,
        d_real: torch.Tensor,
        d_fake: torch.Tensor,
        real_images: Optional[torch.Tensor] = None,
        step: int = 0
    ) -> Tuple[torch.Tensor, dict]:
        loss_dict = {}
        
        d_loss = discriminator_loss_logistic(d_real, d_fake)
        loss_dict['d_adv'] = d_loss.item()
        total_loss = d_loss
        
        # R1 penalty (lazy)
        if real_images is not None and step % self.lazy_reg_interval == 0:
            r1 = r1_penalty(d_real, real_images)
            total_loss = total_loss + (self.r1_gamma / 2) * r1
            loss_dict['d_r1'] = r1.item()
        
        loss_dict['d_total'] = total_loss.item()
        
        loss_dict['d_real_mean'] = d_real.mean().item()
        loss_dict['d_fake_mean'] = d_fake.mean().item()
        
        return total_loss, loss_dict


def compute_gradient_penalty(
    discriminator: nn.Module,
    real: torch.Tensor,
    fake: torch.Tensor,
    device: torch.device
) -> torch.Tensor:
    """WGAN-GP gradient penalty (alternative to R1)."""
    batch_size = real.shape[0]
    alpha = torch.rand(batch_size, 1, 1, 1, device=device)
    
    interpolated = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
    d_interpolated = discriminator(interpolated)
    
    grad = torch.autograd.grad(
        outputs=d_interpolated,
        inputs=interpolated,
        grad_outputs=torch.ones_like(d_interpolated),
        create_graph=True,
        retain_graph=True
    )[0]
    
    grad_norm = grad.view(batch_size, -1).norm(2, dim=1)
    penalty = ((grad_norm - 1) ** 2).mean()
    
    return penalty
