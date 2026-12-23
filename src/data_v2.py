"""Dataset, normalizer and data loaders."""

import random
import numpy as np
import math
import pandas as pd
from PIL import Image
from pathlib import Path
from typing import Dict, Optional, Tuple, List
from collections import Counter

import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def stratified_split(
    df: pd.DataFrame,
    train_ratio: float = 0.9,
    val_ratio: float = 0.05,
    test_ratio: float = 0.05,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split data indices stratified by has_sem to ensure all splits have images."""
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1"
    
    indices = np.arange(len(df))
    stratify = df['has_sem'].values
    empty = np.array([], dtype=indices.dtype)

    # check if stratification is possible (need at least 2 classes)
    use_stratify = len(np.unique(stratify)) >= 2
    if not use_stratify:
        print("  Warning: Cannot stratify (single class). Using random split.")

    # zero-ratio cases (e.g. val=test=0 when the held-out split is given separately):
    # train_test_split cannot return an empty split, so handle them here
    if val_ratio + test_ratio <= 1e-12:
        train_idx, val_idx, test_idx = indices, empty, empty
    else:
        train_idx, temp_idx = train_test_split(
            indices,
            train_size=train_ratio,
            stratify=stratify if use_stratify else None,
            random_state=random_state
        )
        if val_ratio <= 1e-12:                   # only test requested
            val_idx, test_idx = empty, temp_idx
        elif test_ratio <= 1e-12:                # only val requested
            val_idx, test_idx = temp_idx, empty
        else:
            val_relative_ratio = val_ratio / (val_ratio + test_ratio)
            val_idx, test_idx = train_test_split(
                temp_idx,
                train_size=val_relative_ratio,
                stratify=stratify[temp_idx] if use_stratify else None,
                random_state=random_state
            )

    for name, idx in [('Train', train_idx), ('Val', val_idx), ('Test', test_idx)]:
        n_total = len(idx)
        n_img = df.iloc[idx]['has_sem'].sum()
        print(f"  {name}: {n_total} samples ({n_img} with images)")
    
    return train_idx, val_idx, test_idx


COMPOSITION_COLS = [
    'Fe_at_pct', 'Cr_at_pct', 'Ni_at_pct', 'Al_at_pct', 'Ti_at_pct',
    'Mo_at_pct', 'Zr_at_pct', 'C_at_pct', 'X_at_pct'
]

MECHANICAL_COLS = ['YS_MPa', 'UTS_MPa', 'elongation_pct']

CONDITION_COLS = ['magnification', 'test_temp_C']  # magnification is per-image, test_temp_C is per-sample

IMAGE_SIZE = 256


class Normalizer:
    """Handles normalization for tabular data using StandardScaler."""
    
    def __init__(self):
        self.comp_scaler = StandardScaler()
        self.mech_scaler = StandardScaler()
        self.cond_scaler = StandardScaler()
        self.is_fitted = False
    
    def fit(self, df: pd.DataFrame, magnifications: list = None):
        comp_data = df[COMPOSITION_COLS].values.astype(np.float32)
        self.comp_scaler.fit(comp_data)
        
        mech_mask = df[MECHANICAL_COLS].notna().all(axis=1)
        if mech_mask.sum() > 0:
            mech_data = df.loc[mech_mask, MECHANICAL_COLS].values.astype(np.float32)
            self.mech_scaler.fit(mech_data)
        else:
            # fallback: fit with zeros to prevent NotFittedError
            # transform_mech will only be called if has_mech=True,
            # but this prevents crashes if val/test has mech data but train doesn't
            fallback_mech = np.zeros((1, len(MECHANICAL_COLS)), dtype=np.float32)
            self.mech_scaler.fit(fallback_mech)
            print("  Warning: No mechanical data in training set. Using fallback scaler.")
        
        # fit condition scaler: [log10(magnification), test_temp_C]
        if magnifications is not None and len(magnifications) > 0:
            log_mags = np.log10(np.array(magnifications, dtype=np.float32))
            # get test_temp_C values, fill NaN with 25 (room temp)
            test_temps = df['test_temp_C'].fillna(25.0).values.astype(np.float32)
            # expand test_temps to match magnifications (repeat for each mag)
            # for fitting, we use all combinations
            cond_data = []
            for log_mag in log_mags:
                for temp in test_temps[:min(len(test_temps), 100)]:  # Sample to avoid explosion
                    cond_data.append([log_mag, temp])
            cond_data = np.array(cond_data, dtype=np.float32)
            self.cond_scaler.fit(cond_data)
        
        self.is_fitted = True
    
    def transform_comp(self, values: np.ndarray) -> np.ndarray:
        return self.comp_scaler.transform(values.reshape(1, -1))[0]
    
    def transform_mech(self, values: np.ndarray) -> np.ndarray:
        return self.mech_scaler.transform(values.reshape(1, -1))[0]
    
    def transform_cond(self, magnification: float, test_temp: float) -> np.ndarray:
        log_mag = np.log10(magnification)
        cond = np.array([[log_mag, test_temp]], dtype=np.float32)
        return self.cond_scaler.transform(cond)[0]
    
    def inverse_comp(self, values: np.ndarray) -> np.ndarray:
        return self.comp_scaler.inverse_transform(values.reshape(1, -1))[0]
    
    def inverse_mech(self, values: np.ndarray) -> np.ndarray:
        return self.mech_scaler.inverse_transform(values.reshape(1, -1))[0]
    
    def inverse_cond(self, values: np.ndarray) -> np.ndarray:
        """Inverse transform conditions, returns [magnification, test_temp_C]."""
        cond = self.cond_scaler.inverse_transform(values.reshape(1, -1))[0]
        cond[0] = 10 ** cond[0]  # Convert log_mag back to magnification
        return cond


class HEADataset(Dataset):
    """Dataset for HEA multimodal data."""
    
    def __init__(
        self,
        df: pd.DataFrame,
        indices: np.ndarray,
        image_dir: Path,
        normalizer: Normalizer,
        img_size: int = 256,
        img_size_raw: int = None,  # raw crop size before downsampling
        is_train: bool = True,
        augment: bool = True,
        min_magnification: int = 2000,
        image_only: bool = False,
        exclude_images: set = None,        # image filenames to drop from the pool
        include_only_images: set = None    # if set, keep only these image filenames
    ):
        self.df = df.iloc[indices].reset_index(drop=True)
        self.original_indices = indices
        self.image_dir = Path(image_dir)
        self.normalizer = normalizer
        self.img_size = img_size
        self.img_size_raw = img_size_raw if img_size_raw is not None else img_size
        self.is_train = is_train
        self.augment = augment and is_train
        self.min_magnification = min_magnification
        self.image_only = image_only
        # image-level holdout (e.g. Test-B magnification holdout). Default None = no-op.
        self.exclude_images = set(exclude_images) if exclude_images else None
        self.include_only_images = set(include_only_images) if include_only_images is not None else None
        
        assert self.img_size_raw >= self.img_size, \
            f"img_size_raw ({self.img_size_raw}) must be >= img_size ({self.img_size})"
        
        if self.img_size_raw != self.img_size:
            print(f"  Downsampling: {self.img_size_raw}x{self.img_size_raw} -> {self.img_size}x{self.img_size}")
        
        self._parse_image_info()
        
        if self.image_only:
            self._filter_to_image_samples()
    
    def _parse_image_info(self):
        self.image_dict = {}
        n_with_images = 0
        self.all_magnifications = []  # Collect for normalizer fitting
        
        for idx, row in self.df.iterrows():
            has_sem = row.get('has_sem', 0)
            filenames = row.get('sem_filenames', '')
            magnifications = row.get('sem_magnifications', '')
            test_temp = row.get('test_temp_C', 25.0)  # Default room temp
            if pd.isna(test_temp):
                test_temp = 25.0
            
            if has_sem == 1 and pd.notna(filenames) and filenames:
                files = str(filenames).split(';')
                mags = str(magnifications).split(';')
                
                mag_to_files = {}
                for fname, mag_str in zip(files, mags):
                    try:
                        fn = fname.strip()
                        # image-level holdout filtering (default no-op)
                        if self.exclude_images is not None and fn in self.exclude_images:
                            continue
                        if self.include_only_images is not None and fn not in self.include_only_images:
                            continue
                        mag = int(float(mag_str))
                        if mag >= self.min_magnification:
                            if mag not in mag_to_files:
                                mag_to_files[mag] = []
                            mag_to_files[mag].append(fn)
                            self.all_magnifications.append(mag)
                    except (ValueError, TypeError):
                        continue
                
                if mag_to_files:
                    self.image_dict[idx] = {
                        'mag_to_files': mag_to_files,
                        'test_temp': test_temp
                    }
                    n_with_images += 1
        
        print(f"  Samples with valid images (mag >= {self.min_magnification}): {n_with_images}")
        
        all_mags = []
        for info in self.image_dict.values():
            all_mags.extend(info['mag_to_files'].keys())
        if all_mags:
            print(f"  Magnifications: {dict(Counter(all_mags))}")
    
    def _filter_to_image_samples(self):
        image_indices = sorted(list(self.image_dict.keys()))
        
        if len(image_indices) == 0:
            raise ValueError("No samples with valid images found! Cannot use image_only=True.")
        
        n_before = len(self.df)
        
        self.df = self.df.iloc[image_indices].reset_index(drop=True)
        
        old_image_dict = self.image_dict
        self.image_dict = {}
        for new_idx, old_idx in enumerate(image_indices):
            self.image_dict[new_idx] = old_image_dict[old_idx]
        
        print(f"  [image_only] Filtered: {n_before} -> {len(self.df)} samples (100% with images)")
    
    def _load_image_old(self, filename: str) -> torch.Tensor:
        img_path = self.image_dir / filename
        
        if not img_path.exists():
            print(f"  Warning: Image not found: {img_path}")
            return torch.zeros(1, self.img_size, self.img_size)
        
        img = Image.open(img_path).convert('L')
        w, h = img.size
        
        if w >= self.img_size_raw and h >= self.img_size_raw:
            if self.is_train:
                left = random.randint(0, w - self.img_size_raw)
                top = random.randint(0, h - self.img_size_raw)
            else:
                left = (w - self.img_size_raw) // 2
                top = (h - self.img_size_raw) // 2
            img = img.crop((left, top, left + self.img_size_raw, top + self.img_size_raw))
        else:
            img = img.resize((self.img_size_raw, self.img_size_raw), Image.BILINEAR)
        
        # downsample to img_size (removes high-freq artifacts)
        if self.img_size != self.img_size_raw:
            img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        
        img_array = np.array(img, dtype=np.float32) / 255.0
        img_tensor = torch.from_numpy(img_array).unsqueeze(0)
        
        return img_tensor

    def _load_image(self, filename: str) -> torch.Tensor:
            img_path = self.image_dir / filename
            
            if not img_path.exists():
                print(f"  Warning: Image not found: {img_path}")
                return torch.zeros(1, self.img_size, self.img_size)
            
            img = Image.open(img_path).convert('L')
            w, h = img.size
            
            # random rotation within +/-30 deg on the full micrograph (train only);
            # rot_margin keeps the crop away from the black corners
            rot_margin = 0
            if self.is_train and random.random() < 0.5:
                angle = random.uniform(-30, 30)
                if abs(angle) > 0.5:                                # skip very small angles
                    img = img.rotate(
                        angle,
                        resample=Image.BILINEAR,
                        expand=False,
                        fillcolor=0                                 # corners filled with black
                    )
                    rot_margin = int(math.ceil(
                        max(w, h)
                        * math.sin(math.radians(abs(angle)))        # depth of the black corners
                        / 2
                    ))
            
            if w >= self.img_size_raw and h >= self.img_size_raw:
                if self.is_train:
                    left = random.randint(rot_margin, w - self.img_size_raw - rot_margin)
                    top = random.randint(rot_margin, h - self.img_size_raw - rot_margin)
                else:
                    left = (w - self.img_size_raw) // 2
                    top = (h - self.img_size_raw) // 2
                img = img.crop((left, top, left + self.img_size_raw, top + self.img_size_raw))
            else:
                img = img.resize((self.img_size_raw, self.img_size_raw), Image.BILINEAR)
            
            # downsample to img_size (removes high-freq artifacts)
            if self.img_size != self.img_size_raw:
                img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
            
            img_array = np.array(img, dtype=np.float32) / 255.0
            img_tensor = torch.from_numpy(img_array).unsqueeze(0)
            
            return img_tensor

    def _augment_image(self, img: torch.Tensor) -> torch.Tensor:
        k = random.randint(0, 3)
        
        #img = torch.rot90(img, k, dims=(1, 2))
        
        if random.random() > 0.5:
            img = torch.flip(img, dims=(2,))
        if random.random() > 0.5:
            img = torch.flip(img, dims=(1,))
        
        brightness = random.uniform(0.8, 1.2)
        img = img * brightness
        
        contrast = random.uniform(0.8, 1.2)
        mean = img.mean()
        img = (img - mean) * contrast + mean
        
        noise = torch.randn_like(img) * 0.005
        img = img + noise
        
        return torch.clamp(img, 0.0, 1.0)
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        
        # Composition (always available)
        comp_values = row[COMPOSITION_COLS].values.astype(np.float32)
        comp = self.normalizer.transform_comp(comp_values)
        comp = torch.tensor(comp, dtype=torch.float32)
        if self.augment:
            comp = comp + torch.randn_like(comp) * 0.05
        has_comp = True
        
        # Mechanical (may be missing)
        mech_values = row[MECHANICAL_COLS].values
        has_mech = pd.notna(mech_values).all()
        if has_mech:
            mech = self.normalizer.transform_mech(mech_values.astype(np.float32))
            mech = torch.tensor(mech, dtype=torch.float32)
            if self.augment:
                mech = mech + torch.randn_like(mech) * 0.05
        else:
            mech = torch.zeros(len(MECHANICAL_COLS), dtype=torch.float32)
        
        # image and conditions (conditions are tied to the image)
        if idx in self.image_dict:
            img_info = self.image_dict[idx]
            mag_to_files = img_info['mag_to_files']
            test_temp = img_info['test_temp']
            
            selected_mag = random.choice(list(mag_to_files.keys()))
            selected_file = random.choice(mag_to_files[selected_mag])
            
            img = self._load_image(selected_file)
            if self.augment:
                img = self._augment_image(img)
            has_img = True
            
            # conditions: [log10(magnification), test_temp_C] normalized
            cond = self.normalizer.transform_cond(float(selected_mag), float(test_temp))
            cond = torch.tensor(cond, dtype=torch.float32)
            if self.augment:
                cond = cond + torch.randn_like(cond) * 0.05
            has_cond = True
        else:
            #img = torch.zeros(1, self.img_size, self.img_size, dtype=torch.float32)
            #cond = torch.zeros(2, dtype=torch.float32)
            #has_img = False
            #has_cond = False
            img = torch.zeros(1, self.img_size, self.img_size, dtype=torch.float32)
            test_temp = row.get('test_temp_C', None)
            if pd.notna(test_temp) and len(self.all_magnifications) > 0:
                sampled_mag = random.choice(self.all_magnifications)
                cond = self.normalizer.transform_cond(float(sampled_mag), float(test_temp))
                cond = torch.tensor(cond, dtype=torch.float32)
                if self.augment:
                    cond = cond + torch.randn_like(cond) * 0.05
                has_cond = True
            else:
                cond = torch.zeros(2, dtype=torch.float32)
                has_cond = False
            has_img = False
        
        return {
            'comp': comp,
            'mech': mech,
            'cond': cond,
            'img': img,
            'has_comp': torch.tensor(has_comp),
            'has_mech': torch.tensor(has_mech),
            'has_cond': torch.tensor(has_cond),
            'has_img': torch.tensor(has_img),
            'idx': torch.tensor(idx)
        }


def create_dataloaders(
    csv_path: Path,
    image_dir: Path,
    batch_size: int = 8,
    num_workers: int = 0,
    img_size: int = 256,
    img_size_raw: int = None,
    min_magnification: int = 2000,
    train_ratio: float = 0.9,
    val_ratio: float = 0.05,
    test_ratio: float = 0.05,
    random_state: int = 42,
    image_only: bool = False
) -> Tuple[DataLoader, DataLoader, DataLoader, Normalizer]:
    """Create train/val/test dataloaders with stratified split."""
    csv_path = Path(csv_path)
    image_dir = Path(image_dir)
    
    if img_size_raw is None:
        img_size_raw = img_size
    
    print(f"Loading data from {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"  Total samples: {len(df)}")
    print(f"  Samples with images: {df['has_sem'].sum()}")
    print(f"  Image size: {img_size_raw} -> {img_size}")
    
    if image_only:
        print(f"  [image_only=True] Will filter to image samples only")
    
    print(f"\nSplitting data ({train_ratio:.0%}/{val_ratio:.0%}/{test_ratio:.0%}):")
    train_idx, val_idx, test_idx = stratified_split(
        df, train_ratio, val_ratio, test_ratio, random_state
    )
    
    temp_normalizer = Normalizer()
    temp_normalizer.comp_scaler.fit(df[COMPOSITION_COLS].values.astype(np.float32))
    mech_data = df[MECHANICAL_COLS].dropna().values.astype(np.float32)
    if len(mech_data) > 0:
        temp_normalizer.mech_scaler.fit(mech_data)
    else:
        temp_normalizer.mech_scaler.fit(np.zeros((1, len(MECHANICAL_COLS)), dtype=np.float32))
    temp_normalizer.cond_scaler.fit(np.array([[3.3, 25.0], [4.0, 25.0]]))  # Temp fit
    
    print("\nCollecting magnifications from train set...")
    temp_dataset = HEADataset(
        df=df, indices=train_idx, image_dir=image_dir,
        normalizer=temp_normalizer, img_size=img_size, img_size_raw=img_size_raw,
        is_train=True, augment=False, min_magnification=min_magnification,
        image_only=image_only
    )
    
    normalizer = Normalizer()
    normalizer.fit(df.iloc[train_idx], magnifications=temp_dataset.all_magnifications)
    
    print("\nCreating train dataset:")
    train_dataset = HEADataset(
        df=df, indices=train_idx, image_dir=image_dir,
        normalizer=normalizer, img_size=img_size, img_size_raw=img_size_raw,
        is_train=True, augment=True, min_magnification=min_magnification,
        image_only=image_only
    )
    
    print("\nCreating val dataset:")
    val_dataset = HEADataset(
        df=df, indices=val_idx, image_dir=image_dir,
        normalizer=normalizer, img_size=img_size, img_size_raw=img_size_raw,
        is_train=False, augment=False, min_magnification=min_magnification,
        image_only=image_only
    )
    
    print("\nCreating test dataset:")
    test_dataset = HEADataset(
        df=df, indices=test_idx, image_dir=image_dir,
        normalizer=normalizer, img_size=img_size, img_size_raw=img_size_raw,
        is_train=False, augment=False, min_magnification=min_magnification,
        image_only=image_only
    )
    
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True, drop_last=False
    )
    
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True, drop_last=False
    )
    
    return train_loader, val_loader, test_loader, normalizer


def create_dataloader(
    csv_path: Path,
    image_dir: Path,
    batch_size: int = 8,
    shuffle: bool = True,
    num_workers: int = 0,
    img_size: int = 256,
    img_size_raw: int = None,
    augment: bool = True,
    min_magnification: int = 2000,
    image_only: bool = False
) -> Tuple[DataLoader, HEADataset]:
    """Create single dataloader (all data, no split)."""
    csv_path = Path(csv_path)
    image_dir = Path(image_dir)
    
    if img_size_raw is None:
        img_size_raw = img_size
    
    print(f"Loading data from {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"  Total samples: {len(df)}")
    print(f"  Image size: {img_size_raw} -> {img_size}")
    
    if image_only:
        print(f"  [image_only=True] Will filter to image samples only")
    
    temp_normalizer = Normalizer()
    temp_normalizer.comp_scaler.fit(df[COMPOSITION_COLS].values.astype(np.float32))
    mech_data = df[MECHANICAL_COLS].dropna().values.astype(np.float32)
    if len(mech_data) > 0:
        temp_normalizer.mech_scaler.fit(mech_data)
    else:
        temp_normalizer.mech_scaler.fit(np.zeros((1, len(MECHANICAL_COLS)), dtype=np.float32))
    temp_normalizer.cond_scaler.fit(np.array([[3.3, 25.0], [4.0, 25.0]]))  # Temp fit
    
    indices = np.arange(len(df))
    temp_dataset = HEADataset(
        df=df, indices=indices, image_dir=image_dir,
        normalizer=temp_normalizer, img_size=img_size, img_size_raw=img_size_raw,
        is_train=True, augment=False, min_magnification=min_magnification,
        image_only=image_only
    )
    
    normalizer = Normalizer()
    normalizer.fit(df, magnifications=temp_dataset.all_magnifications)
    
    dataset = HEADataset(
        df=df, indices=indices, image_dir=image_dir,
        normalizer=normalizer, img_size=img_size, img_size_raw=img_size_raw,
        is_train=True, augment=augment, min_magnification=min_magnification,
        image_only=image_only
    )
    
    dataloader = DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, pin_memory=True, drop_last=True
    )
    
    return dataloader, dataset


def verify_data(dataset: HEADataset, num_samples: int = 3):
    """Print data verification info."""
    print("\n" + "="*50)
    print("DATA VERIFICATION")
    print("="*50)
    
    n_with_img = len(dataset.image_dict)
    n_total = len(dataset)
    print(f"Total samples: {n_total}")
    print(f"Samples with images: {n_with_img} ({100*n_with_img/n_total:.1f}%)")
    print(f"Image size: {dataset.img_size_raw} -> {dataset.img_size}")
    
    if dataset.image_only:
        print(f"[image_only=True] All samples have images")
    
    print(f"\nChecking {num_samples} samples with images:")
    img_indices = list(dataset.image_dict.keys())[:num_samples]
    
    for idx in img_indices:
        sample = dataset[idx]
        print(f"  idx={idx}: comp={sample['comp'].shape}, mech={sample['mech'].shape}, "
              f"img={sample['img'].shape}, has_img={sample['has_img'].item()}")
    
    print("="*50)


def plot_samples(dataset: HEADataset, num_samples: int = 4):
    import matplotlib.pyplot as plt
    
    img_indices = list(dataset.image_dict.keys())[:num_samples]
    
    fig, axes = plt.subplots(1, num_samples, figsize=(4*num_samples, 4))
    if num_samples == 1:
        axes = [axes]
    
    for ax, idx in zip(axes, img_indices):
        sample = dataset[idx]
        img = sample['img'].squeeze().numpy()
        ax.imshow(img, cmap='gray')
        ax.set_title(f"idx={idx}\n{dataset.img_size}x{dataset.img_size}")
        ax.axis('off')
    
    plt.tight_layout()
    return fig
