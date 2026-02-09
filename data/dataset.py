"""
PyTorch Dataset for Dual-SR

Provides paired (LR1, LR2, HR) images for training and evaluation.
"""

import os
from pathlib import Path
from typing import Tuple, Optional, List

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
import random


class DualSRDataset(Dataset):
    """
    Dataset class for dual low-resolution super-resolution.
    
    Returns:
        Tuple of (lr1, lr2, hr) tensors, each of shape (C, H, W)
    """
    
    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        augment: bool = True,
        hr_size: int = 256,
        lr_size: int = 64
    ):
        """
        Args:
            root_dir: Root directory containing train/val/test splits
            split: One of 'train', 'val', 'test'
            augment: Whether to apply data augmentation (only for training)
            hr_size: Expected HR image size
            lr_size: Expected LR image size
        """
        self.root_dir = Path(root_dir)
        self.split = split
        self.augment = augment and (split == "train")
        self.hr_size = hr_size
        self.lr_size = lr_size
        
        # Setup paths
        self.hr_dir = self.root_dir / split / "hr"
        self.lr1_dir = self.root_dir / split / "lr1"
        self.lr2_dir = self.root_dir / split / "lr2"
        
        # Verify directories exist
        assert self.hr_dir.exists(), f"HR directory not found: {self.hr_dir}"
        assert self.lr1_dir.exists(), f"LR1 directory not found: {self.lr1_dir}"
        assert self.lr2_dir.exists(), f"LR2 directory not found: {self.lr2_dir}"
        
        # Get image filenames
        self.image_names = sorted([
            f for f in os.listdir(self.hr_dir)
            if f.endswith(('.png', '.jpg', '.jpeg', '.tif'))
        ])
        
        # Basic transforms
        self.to_tensor = transforms.ToTensor()
    
    def __len__(self) -> int:
        return len(self.image_names)
    
    def _load_image(self, path: Path) -> Image.Image:
        """Load image as RGB."""
        return Image.open(path).convert('RGB')
    
    def _apply_augmentation(
        self,
        lr1: Image.Image,
        lr2: Image.Image,
        hr: Image.Image
    ) -> Tuple[Image.Image, Image.Image, Image.Image]:
        """Apply synchronized augmentation to all three images."""
        
        # Random horizontal flip
        if random.random() > 0.5:
            lr1 = TF.hflip(lr1)
            lr2 = TF.hflip(lr2)
            hr = TF.hflip(hr)
        
        # Random vertical flip
        if random.random() > 0.5:
            lr1 = TF.vflip(lr1)
            lr2 = TF.vflip(lr2)
            hr = TF.vflip(hr)
        
        # Random 90-degree rotation
        if random.random() > 0.5:
            angle = random.choice([90, 180, 270])
            lr1 = TF.rotate(lr1, angle)
            lr2 = TF.rotate(lr2, angle)
            hr = TF.rotate(hr, angle)
        
        return lr1, lr2, hr
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get a sample.
        
        Returns:
            Tuple of (lr1, lr2, hr) tensors
        """
        img_name = self.image_names[idx]
        
        # Load images
        hr = self._load_image(self.hr_dir / img_name)
        lr1 = self._load_image(self.lr1_dir / img_name)
        lr2 = self._load_image(self.lr2_dir / img_name)
        
        # Apply augmentation
        if self.augment:
            lr1, lr2, hr = self._apply_augmentation(lr1, lr2, hr)
        
        # Convert to tensors (normalized to [0, 1])
        hr_tensor = self.to_tensor(hr)
        lr1_tensor = self.to_tensor(lr1)
        lr2_tensor = self.to_tensor(lr2)
        
        return lr1_tensor, lr2_tensor, hr_tensor


class DualSRInferenceDataset(Dataset):
    """
    Dataset for inference on arbitrary LR image pairs.
    
    Used for Sentinel-2 evaluation where we provide pre-prepared LR pairs.
    """
    
    def __init__(
        self,
        lr1_dir: str,
        lr2_dir: str,
        hr_dir: Optional[str] = None
    ):
        """
        Args:
            lr1_dir: Directory containing LR1 images
            lr2_dir: Directory containing LR2 images
            hr_dir: Optional directory containing HR images (for evaluation)
        """
        self.lr1_dir = Path(lr1_dir)
        self.lr2_dir = Path(lr2_dir)
        self.hr_dir = Path(hr_dir) if hr_dir else None
        
        # Get image filenames (assume same names in both directories)
        self.image_names = sorted([
            f for f in os.listdir(self.lr1_dir)
            if f.endswith(('.png', '.jpg', '.jpeg', '.tif'))
        ])
        
        self.to_tensor = transforms.ToTensor()
    
    def __len__(self) -> int:
        return len(self.image_names)
    
    def __getitem__(self, idx: int):
        img_name = self.image_names[idx]
        
        lr1 = Image.open(self.lr1_dir / img_name).convert('RGB')
        lr2 = Image.open(self.lr2_dir / img_name).convert('RGB')
        
        lr1_tensor = self.to_tensor(lr1)
        lr2_tensor = self.to_tensor(lr2)
        
        if self.hr_dir and (self.hr_dir / img_name).exists():
            hr = Image.open(self.hr_dir / img_name).convert('RGB')
            hr_tensor = self.to_tensor(hr)
            return lr1_tensor, lr2_tensor, hr_tensor, img_name
        
        return lr1_tensor, lr2_tensor, img_name


def get_dataloaders(
    dataset_dir: str,
    batch_size: int = 16,
    num_workers: int = 4,
    augment: bool = True
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """
    Create train, validation, and test dataloaders.
    
    Args:
        dataset_dir: Root directory of the dataset
        batch_size: Batch size
        num_workers: Number of data loading workers
        augment: Whether to use data augmentation for training
    
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    train_dataset = DualSRDataset(dataset_dir, split="train", augment=augment)
    val_dataset = DualSRDataset(dataset_dir, split="val", augment=False)
    test_dataset = DualSRDataset(dataset_dir, split="test", augment=False)
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader
