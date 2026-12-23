"""PoE-GAN model."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Any

from encoders_v2 import (
    CompositionEncoder,
    MechanicalEncoder,
    ConditionEncoder,
    ImageEncoder,
    MappingNetwork
)
from decoders_v2 import (
    CompositionDecoder,
    MechanicalDecoder,
    ConditionDecoder,
    StyleImageDecoder,
    SimpleImageDecoder
)
from poe_v2 import PoEFusion, reparameterize


class PoEGAN(nn.Module):
    """Product-of-experts GAN."""
    
    def __init__(
        self,
        latent_dim: int = 256,
        style_dim: int = 256,
        mapping_layers: int = 6,
        img_channels: int = 1,
        img_size: int = 256,
        enc_base_channels: int = 32,
        dec_base_channels: int = 512,
        use_simple_decoder: bool = False,
        dropout_rate: float = 0.1,
        img_encoder: Optional[nn.Module] = None,  # inject custom image encoder (e.g. DINOv2)
        img_decoder: Optional[nn.Module] = None   # inject custom image decoder (e.g. StyleGAN2)
    ):
        super().__init__()
        
        self.latent_dim = latent_dim
        self.style_dim = style_dim
        self.img_size = img_size
        
        self.comp_encoder = CompositionEncoder(latent_dim=latent_dim, dropout=dropout_rate)
        self.mech_encoder = MechanicalEncoder(latent_dim=latent_dim, dropout=dropout_rate)
        self.cond_encoder = ConditionEncoder(latent_dim=latent_dim, dropout=dropout_rate)
        self.img_encoder = img_encoder if img_encoder is not None else ImageEncoder(
            in_channels=img_channels,
            latent_dim=latent_dim,
            base_channels=enc_base_channels,
            img_resolution=img_size
        )
        
        self.poe = PoEFusion(latent_dim=latent_dim, prior_var=1.0)
        
        self.mapping = MappingNetwork(
            latent_dim=latent_dim,
            style_dim=style_dim,
            num_layers=mapping_layers
        )
        
        self.comp_decoder = CompositionDecoder(style_dim=style_dim, dropout=dropout_rate)
        self.mech_decoder = MechanicalDecoder(style_dim=style_dim, dropout=dropout_rate)
        self.cond_decoder = ConditionDecoder(style_dim=style_dim, dropout=dropout_rate)
        
        if img_decoder is not None:
            self.img_decoder = img_decoder
        elif use_simple_decoder:
            self.img_decoder = SimpleImageDecoder(
                style_dim=style_dim,
                out_channels=img_channels,
                base_channels=dec_base_channels,
                img_resolution=img_size
            )
        else:
            self.img_decoder = StyleImageDecoder(
                style_dim=style_dim,
                out_channels=img_channels,
                base_channels=dec_base_channels,
                img_resolution=img_size
            )

        self.use_simple_decoder = use_simple_decoder
        
        # modality dropout probability (set during training)
        self.modality_dropout_prob = 0.0
        
        # unconditional training probability (sample from prior only)
        self.unconditional_prob = 0.0
    
    def set_modality_dropout(self, prob: float):
        """Set modality dropout probability for training."""
        self.modality_dropout_prob = prob
    
    def set_unconditional_prob(self, prob: float):
        """Set unconditional training probability (sample from prior only)."""
        self.unconditional_prob = prob
    
    def _apply_modality_dropout(
        self,
        has_comp: torch.Tensor,
        has_mech: torch.Tensor,
        has_cond: torch.Tensor,
        has_img: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self.training:
            return has_comp, has_mech, has_cond, has_img
        
        batch_size = has_comp.shape[0]
        device = has_comp.device
        
        # unconditional training - drop all modalities for some samples
        if self.unconditional_prob > 0:
            # per-sample decision: True = drop all modalities (train from prior)
            drop_all = torch.rand(batch_size, device=device) < self.unconditional_prob
            
            use_comp = has_comp.clone()
            use_mech = has_mech.clone()
            use_cond = has_cond.clone()
            use_img = has_img.clone()
            
            # for samples marked drop_all, set all masks to False
            use_comp[drop_all] = False
            use_mech[drop_all] = False
            use_cond[drop_all] = False
            use_img[drop_all] = False
            
            if self.modality_dropout_prob > 0:
                keep_comp = torch.rand(batch_size, device=device) > self.modality_dropout_prob
                keep_mech = torch.rand(batch_size, device=device) > self.modality_dropout_prob
                keep_cond = torch.rand(batch_size, device=device) > self.modality_dropout_prob
                keep_img = torch.rand(batch_size, device=device) > self.modality_dropout_prob
                
                # only apply to samples not marked for unconditional
                use_comp = use_comp & (drop_all | keep_comp)
                use_mech = use_mech & (drop_all | keep_mech)
                use_cond = use_cond & (drop_all | keep_cond)
                use_img = use_img & (drop_all | keep_img)
            
            return use_comp, use_mech, use_cond, use_img
        
        # original modality dropout logic (no unconditional)
        if self.modality_dropout_prob == 0:
            return has_comp, has_mech, has_cond, has_img
        
        # random dropout masks (True = keep)
        keep_comp = torch.rand(batch_size, device=device) > self.modality_dropout_prob
        keep_mech = torch.rand(batch_size, device=device) > self.modality_dropout_prob
        keep_cond = torch.rand(batch_size, device=device) > self.modality_dropout_prob
        keep_img = torch.rand(batch_size, device=device) > self.modality_dropout_prob
        
        # apply: only use if both available and kept
        use_comp = has_comp & keep_comp
        use_mech = has_mech & keep_mech
        use_cond = has_cond & keep_cond
        use_img = has_img & keep_img
        
        return use_comp, use_mech, use_cond, use_img
    
    def encode(
        self,
        comp: Optional[torch.Tensor] = None,
        mech: Optional[torch.Tensor] = None,
        cond: Optional[torch.Tensor] = None,
        img: Optional[torch.Tensor] = None,
        has_comp: Optional[torch.Tensor] = None,
        has_mech: Optional[torch.Tensor] = None,
        has_cond: Optional[torch.Tensor] = None,
        has_img: Optional[torch.Tensor] = None,
        apply_dropout: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Tuple]]:
        """Encode modalities and fuse with PoE."""
        if comp is not None:
            batch_size = comp.shape[0]
            device = comp.device
            dtype = comp.dtype
        elif mech is not None:
            batch_size = mech.shape[0]
            device = mech.device
            dtype = mech.dtype
        elif cond is not None:
            batch_size = cond.shape[0]
            device = cond.device
            dtype = cond.dtype
        elif img is not None:
            batch_size = img.shape[0]
            device = img.device
            dtype = img.dtype
        else:
            raise ValueError("At least one modality must be provided")
        
        # default availability: assume available if data provided
        if has_comp is None:
            has_comp = torch.ones(batch_size, dtype=torch.bool, device=device) if comp is not None else torch.zeros(batch_size, dtype=torch.bool, device=device)
        if has_mech is None:
            has_mech = torch.ones(batch_size, dtype=torch.bool, device=device) if mech is not None else torch.zeros(batch_size, dtype=torch.bool, device=device)
        if has_cond is None:
            has_cond = torch.ones(batch_size, dtype=torch.bool, device=device) if cond is not None else torch.zeros(batch_size, dtype=torch.bool, device=device)
        if has_img is None:
            has_img = torch.ones(batch_size, dtype=torch.bool, device=device) if img is not None else torch.zeros(batch_size, dtype=torch.bool, device=device)
        
        if apply_dropout:
            use_comp, use_mech, use_cond, use_img = self._apply_modality_dropout(
                has_comp, has_mech, has_cond, has_img
            )
        else:
            use_comp, use_mech, use_cond, use_img = has_comp, has_mech, has_cond, has_img
        
        modality_params = {}
        
        if comp is not None:
            mu_c, logvar_c = self.comp_encoder(comp)
            modality_params['comp'] = (mu_c, logvar_c, use_comp)
        
        if mech is not None:
            mu_m, logvar_m = self.mech_encoder(mech)
            modality_params['mech'] = (mu_m, logvar_m, use_mech)
        
        if cond is not None:
            mu_cond, logvar_cond = self.cond_encoder(cond)
            modality_params['cond'] = (mu_cond, logvar_cond, use_cond)
        
        if img is not None:
            mu_i, logvar_i = self.img_encoder(img)
            modality_params['img'] = (mu_i, logvar_i, use_img)
        
        # PoE fusion: process each sample based on its available modalities
        # for efficiency, we'll do batch processing with masking
        
        precision = torch.ones(batch_size, self.latent_dim, device=device, dtype=dtype)
        weighted_mean = torch.zeros(batch_size, self.latent_dim, device=device, dtype=dtype)
        
        for key, (mu, logvar, use_mask) in modality_params.items():
            mask = use_mask.float().unsqueeze(1)  # (B, 1)
            
            var = torch.exp(logvar) + 1e-8
            prec = 1.0 / var
            
            precision = precision + mask * prec
            weighted_mean = weighted_mean + mask * (prec * mu)
        
        mu_fused = weighted_mean / precision
        var_fused = 1.0 / precision
        logvar_fused = torch.log(var_fused + 1e-8)
        
        z = reparameterize(mu_fused, logvar_fused)
        
        return z, mu_fused, logvar_fused, modality_params
    
    def decode(
        self,
        w: torch.Tensor,
        noise: Optional[list] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decode from style vector w."""
        comp = self.comp_decoder(w)
        mech = self.mech_decoder(w)
        cond = self.cond_decoder(w)
        
        if self.use_simple_decoder:
            img = self.img_decoder(w)
        else:
            if noise is None:
                noise = self.img_decoder.get_noise(w.shape[0], w.device)
            img = self.img_decoder(w, noise)
        
        return img, comp, mech, cond
    
    def forward(
        self,
        comp: Optional[torch.Tensor] = None,
        mech: Optional[torch.Tensor] = None,
        cond: Optional[torch.Tensor] = None,
        img: Optional[torch.Tensor] = None,
        has_comp: Optional[torch.Tensor] = None,
        has_mech: Optional[torch.Tensor] = None,
        has_cond: Optional[torch.Tensor] = None,
        has_img: Optional[torch.Tensor] = None,
        noise: Optional[list] = None
    ) -> Dict[str, torch.Tensor]:
        z, mu, logvar, modality_params = self.encode(
            comp, mech, cond, img, has_comp, has_mech, has_cond, has_img
        )
        
        w = self.mapping(z)
        
        img_out, comp_out, mech_out, cond_out = self.decode(w, noise)
        
        return {
            'img_out': img_out,
            'comp_out': comp_out,
            'mech_out': mech_out,
            'cond_out': cond_out,
            'z': z,
            'w': w,
            'mu': mu,
            'logvar': logvar,
            'modality_params': modality_params
        }
    
    @torch.no_grad()
    def generate_from_composition(
        self,
        comp: torch.Tensor,
        num_samples: int = 1,
        noise: Optional[list] = None
    ) -> torch.Tensor:
        """Generate images from composition only."""
        self.eval()
        
        batch_size = comp.shape[0]
        device = comp.device
        
        mu_c, logvar_c = self.comp_encoder(comp)
        
        # prior: mu=0, var=1, precision=1
        # comp: mu=mu_c, var=exp(logvar_c), precision=exp(-logvar_c)
        precision = 1.0 + torch.exp(-logvar_c)
        mu_fused = (mu_c * torch.exp(-logvar_c)) / precision
        var_fused = 1.0 / precision
        logvar_fused = torch.log(var_fused + 1e-8)
        
        images = []
        for _ in range(num_samples):
            z = reparameterize(mu_fused, logvar_fused)
            w = self.mapping(z)
            
            if self.use_simple_decoder:
                img = self.img_decoder(w)
            else:
                if noise is None:
                    sample_noise = self.img_decoder.get_noise(batch_size, device)
                else:
                    sample_noise = noise
                img = self.img_decoder(w, sample_noise)
            
            images.append(img)
        
        return torch.cat(images, dim=0)
    
    @torch.no_grad()
    def generate_from_mechanical(
        self,
        mech: torch.Tensor,
        num_samples: int = 1,
        noise: Optional[list] = None
    ) -> torch.Tensor:
        """Generate images from mechanical properties only."""
        self.eval()
        
        batch_size = mech.shape[0]
        device = mech.device
        
        mu_m, logvar_m = self.mech_encoder(mech)
        
        precision = 1.0 + torch.exp(-logvar_m)
        mu_fused = (mu_m * torch.exp(-logvar_m)) / precision
        var_fused = 1.0 / precision
        logvar_fused = torch.log(var_fused + 1e-8)
        
        images = []
        for _ in range(num_samples):
            z = reparameterize(mu_fused, logvar_fused)
            w = self.mapping(z)
            
            if self.use_simple_decoder:
                img = self.img_decoder(w)
            else:
                if noise is None:
                    sample_noise = self.img_decoder.get_noise(batch_size, device)
                else:
                    sample_noise = noise
                img = self.img_decoder(w, sample_noise)
            
            images.append(img)
        
        return torch.cat(images, dim=0)
    
    @torch.no_grad()
    def reconstruct_image(
        self,
        img: torch.Tensor,
        noise: Optional[list] = None
    ) -> torch.Tensor:
        """Reconstruct image through encode-decode cycle."""
        self.eval()
        
        mu_i, logvar_i = self.img_encoder(img)
        
        precision = 1.0 + torch.exp(-logvar_i)
        mu_fused = (mu_i * torch.exp(-logvar_i)) / precision
        
        w = self.mapping(mu_fused)
        
        if self.use_simple_decoder:
            img = self.img_decoder(w)
        else:
            if noise is None:
                noise = self.img_decoder.get_noise(img.shape[0], img.device)
            img = self.img_decoder(w, noise)
        
        return img
    
    @torch.no_grad()
    def generate_from_image(
        self,
        img: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict composition, mechanical properties, and conditions from image."""
        self.eval()
        
        mu_i, logvar_i = self.img_encoder(img)
        
        precision = 1.0 + torch.exp(-logvar_i)
        mu_fused = (mu_i * torch.exp(-logvar_i)) / precision
        
        w = self.mapping(mu_fused)
        
        comp = self.comp_decoder(w)
        mech = self.mech_decoder(w)
        cond = self.cond_decoder(w)
        
        return comp, mech, cond
    
    @torch.no_grad()
    def generate_unconditional(
        self,
        batch_size: int,
        device: torch.device,
        noise: Optional[list] = None
    ) -> torch.Tensor:
        """Generate images from prior (unconditional)."""
        self.eval()
        
        z = torch.randn(batch_size, self.latent_dim, device=device)
        
        w = self.mapping(z)
        
        if self.use_simple_decoder:
            img = self.img_decoder(w)
        else:
            if noise is None:
                noise = self.img_decoder.get_noise(batch_size, device)
            img = self.img_decoder(w, noise)
        
        return img
    
    @torch.no_grad()
    def interpolate(
        self,
        start: torch.Tensor,
        end: torch.Tensor,
        steps: int = 10,
        modality: str = 'comp'
    ) -> torch.Tensor:
        """Interpolate in latent space between two inputs."""
        self.eval()
        
        if modality == 'comp':
            encoder = self.comp_encoder
        elif modality == 'mech':
            encoder = self.mech_encoder
        elif modality == 'img':
            encoder = self.img_encoder
        else:
            raise ValueError(f"Unknown modality: {modality}")
        
        if start.dim() == 1:
            start = start.unsqueeze(0)
        if end.dim() == 1:
            end = end.unsqueeze(0)
        
        mu_start, _ = encoder(start)
        mu_end, _ = encoder(end)
        
        # interpolate in latent space
        alphas = torch.linspace(0, 1, steps, device=start.device)
        images = []
        
        for alpha in alphas:
            z = (1 - alpha) * mu_start + alpha * mu_end
            w = self.mapping(z)
            
            if self.use_simple_decoder:
                img = self.img_decoder(w)
            else:
                noise = self.img_decoder.get_noise(1, start.device)
                img = self.img_decoder(w, noise)
            
            images.append(img)
        
        return torch.cat(images, dim=0)
    
    def get_num_params(self) -> Dict[str, int]:
        """Get parameter counts for each component."""
        return {
            'comp_encoder': sum(p.numel() for p in self.comp_encoder.parameters()),
            'mech_encoder': sum(p.numel() for p in self.mech_encoder.parameters()),
            'cond_encoder': sum(p.numel() for p in self.cond_encoder.parameters()),
            'img_encoder': sum(p.numel() for p in self.img_encoder.parameters()),
            'mapping': sum(p.numel() for p in self.mapping.parameters()),
            'comp_decoder': sum(p.numel() for p in self.comp_decoder.parameters()),
            'mech_decoder': sum(p.numel() for p in self.mech_decoder.parameters()),
            'cond_decoder': sum(p.numel() for p in self.cond_decoder.parameters()),
            'img_decoder': sum(p.numel() for p in self.img_decoder.parameters()),
            'total': sum(p.numel() for p in self.parameters())
        }
