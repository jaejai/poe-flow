# Any-to-any PoE-GAN for high-entropy ferritic alloys: training code

Model and training code for the PoE-GAN (PoE-Gauss) and the latent flow matching stage (PoE-flow).
The dataset is not included. The model inputs are described in `PREPROCESSING.md`.

## Files

- `notebooks/train_poegan.ipynb`: PoE-GAN configuration, data, model, losses, training loop, resume from checkpoint
- `flow/run_train_multi.py`: continues PoE-GAN training from a checkpoint without Jupyter (runs the notebook cells)
- `flow/flow_matching.ipynb`: flow matching on the frozen PoE-GAN (latent caching, velocity network, training)
- `src/data_v2.py`: dataset, normalization, image loading and augmentation
- `src/encoders_v2.py`, `src/encoders_dino.py`: tabular encoders, DINOv2 image encoder
- `src/poe_v2.py`: product-of-experts fusion
- `src/decoders_v2.py`, `src/decoders_ada.py`: mapping network, tabular decoders, StyleGAN2-ADA image decoder
- `src/discriminator.py`, `src/discriminator_ada.py`: projection discriminators
- `src/losses_v2.py`, `src/diffaugment.py`, `src/model_v2.py`, `src/utils_v2.py`: losses, DiffAugment, full model, utilities
- `src/ada/`: StyleGAN2-ADA code from NVIDIA (NVIDIA Source Code License, see `src/ada/LICENSE.txt`)

## Required files (not included)

- `data/processed/master_dataset.csv`: data table
- `data/processed/images/all/`: SEM images
- `dino/facebookresearch_dinov2_main/`: DINOv2 repository
- `dino/checkpoints/dinov2_vits14_pretrain.pth`: DINOv2 ViT-S/14 weights
- `checkpoints/pretrained/stylegan2-ada-ffhq-256.pkl`: StyleGAN2-ADA FFHQ 256 checkpoint

Tested with Python 3.14, PyTorch 2.11, torchvision 0.26, NumPy 2.4, scikit-learn 1.9, pandas 3.0, Pillow 12.1.

## Training

1. PoE-GAN: run `notebooks/train_poegan.ipynb` (sections 1-7). The settings are in section 2.
2. Continue from a checkpoint: use the "Load and keep training" section of the notebook, or run from the repository root:

       python flow/run_train_multi.py <gpu> <epochs> data/processed/master_dataset.csv <tag>

3. Flow matching: run `flow/flow_matching.ipynb` with the trained PoE-GAN checkpoint set in `CKPT_NAME`.
