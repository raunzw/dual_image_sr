"""
Data Preparation Script for Dual-SR Project

Downloads UC Merced Land Use Dataset and creates dual low-resolution pairs:
- LR1: Bicubic downsampling (scale=4)
- LR2: Gaussian blur + bicubic downsampling (scale=4)
"""

import os
import shutil
import random
import zipfile
import urllib.request
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image
import cv2
from tqdm import tqdm


# UC Merced dataset URLs (try multiple sources)
UC_MERCED_URLS = [
    "http://weegee.vision.ucmerced.edu/datasets/UCMerced_LandUse.zip",
    "https://huggingface.co/datasets/blanchon/UCMerced_LandUse/resolve/main/UCMerced_LandUse.zip",
]


def download_uc_merced(download_dir: str = "downloads") -> str:
    """Download UC Merced Land Use dataset from available mirrors."""
    os.makedirs(download_dir, exist_ok=True)
    zip_path = os.path.join(download_dir, "UCMerced_LandUse.zip")
    
    if os.path.exists(zip_path):
        print(f"Dataset already downloaded at {zip_path}")
        return zip_path
    
    # Try using requests library with proper headers
    try:
        import requests
        
        urls = [
            "http://weegee.vision.ucmerced.edu/datasets/UCMerced_LandUse.zip",
            "https://storage.googleapis.com/kaggle-data-sets/65/134/bundle/archive.zip?X-Goog-Algorithm=GOOG4-RSA-SHA256",
        ]
        
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        
        for url in urls:
            try:
                print(f"Attempting download from: {url[:60]}...")
                response = requests.get(url, headers=headers, stream=True, timeout=30)
                response.raise_for_status()
                
                total_size = int(response.headers.get('content-length', 0))
                with open(zip_path, 'wb') as f:
                    with tqdm(total=total_size, unit='B', unit_scale=True, desc='Downloading') as pbar:
                        for chunk in response.iter_content(chunk_size=8192):
                            f.write(chunk)
                            pbar.update(len(chunk))
                
                print(f"Downloaded to {zip_path}")
                return zip_path
            except Exception as e:
                print(f"Failed: {e}")
                if os.path.exists(zip_path):
                    os.remove(zip_path)
                continue
    except ImportError:
        print("requests library not available, using urllib...")
    
    # Fallback to urllib
    for url in UC_MERCED_URLS:
        try:
            print(f"Attempting download from: {url}")
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=60) as response:
                with open(zip_path, 'wb') as f:
                    f.write(response.read())
            print(f"Downloaded to {zip_path}")
            return zip_path
        except Exception as e:
            print(f"Failed to download from {url}: {e}")
            if os.path.exists(zip_path):
                os.remove(zip_path)
            continue
    
    raise RuntimeError(
        "Could not download UC Merced dataset from any source.\n"
        "Please manually download from:\n"
        "  https://www.kaggle.com/datasets/apollo2506/landuse-scene-classification\n"
        "  Or: http://weegee.vision.ucmerced.edu/datasets/\n"
        f"And place the zip file at: {zip_path}"
    )


def extract_dataset(zip_path: str, extract_dir: str = "downloads") -> str:
    """Extract the downloaded zip file."""
    dataset_path = os.path.join(extract_dir, "UCMerced_LandUse", "Images")
    
    if os.path.exists(dataset_path):
        print(f"Dataset already extracted at {dataset_path}")
        return dataset_path
    
    print(f"Extracting dataset...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_dir)
    print(f"Extracted to {extract_dir}")
    
    return dataset_path


def create_lr_pair(
    hr_image: np.ndarray,
    scale: int = 4,
    blur_sigma: float = 1.5
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create dual low-resolution images from a high-resolution image.
    
    Args:
        hr_image: High-resolution image (H, W, C)
        scale: Downsampling scale factor
        blur_sigma: Gaussian blur sigma for LR2
    
    Returns:
        Tuple of (LR1, LR2) images
    """
    h, w = hr_image.shape[:2]
    lr_size = (w // scale, h // scale)  # PIL uses (W, H)
    
    # Convert to PIL for bicubic interpolation
    hr_pil = Image.fromarray(hr_image)
    
    # LR1: Pure bicubic downsampling
    lr1_pil = hr_pil.resize(lr_size, Image.BICUBIC)
    lr1 = np.array(lr1_pil)
    
    # LR2: Gaussian blur + bicubic downsampling
    blurred = cv2.GaussianBlur(hr_image, (0, 0), blur_sigma)
    blurred_pil = Image.fromarray(blurred)
    lr2_pil = blurred_pil.resize(lr_size, Image.BICUBIC)
    lr2 = np.array(lr2_pil)
    
    return lr1, lr2


def prepare_uc_merced_dataset(
    dataset_dir: str = "dataset",
    download_dir: str = "downloads",
    train_split: float = 0.70,
    val_split: float = 0.15,
    test_split: float = 0.15,
    scale: int = 4,
    blur_sigma: float = 1.5,
    seed: int = 42
) -> None:
    """
    Prepare UC Merced dataset with dual LR pairs.
    
    Creates the following structure:
    dataset/
    ├── train/
    │   ├── hr/
    │   ├── lr1/
    │   └── lr2/
    ├── val/
    │   ├── hr/
    │   ├── lr1/
    │   └── lr2/
    └── test/
        ├── hr/
        ├── lr1/
        └── lr2/
    """
    assert abs(train_split + val_split + test_split - 1.0) < 1e-6, \
        "Splits must sum to 1.0"
    
    random.seed(seed)
    
    # Download and extract dataset
    zip_path = download_uc_merced(download_dir)
    images_dir = extract_dataset(zip_path, download_dir)
    
    # Create output directories
    splits = ['train', 'val', 'test']
    subdirs = ['hr', 'lr1', 'lr2']
    
    for split in splits:
        for subdir in subdirs:
            path = os.path.join(dataset_dir, split, subdir)
            os.makedirs(path, exist_ok=True)
    
    # Collect all image paths
    image_paths = []
    for class_dir in os.listdir(images_dir):
        class_path = os.path.join(images_dir, class_dir)
        if os.path.isdir(class_path):
            for img_name in os.listdir(class_path):
                if img_name.endswith('.tif'):
                    image_paths.append(os.path.join(class_path, img_name))
    
    print(f"Found {len(image_paths)} images")
    
    # Shuffle and split
    random.shuffle(image_paths)
    n_total = len(image_paths)
    n_train = int(n_total * train_split)
    n_val = int(n_total * val_split)
    
    split_assignments = {}
    for i, path in enumerate(image_paths):
        if i < n_train:
            split_assignments[path] = 'train'
        elif i < n_train + n_val:
            split_assignments[path] = 'val'
        else:
            split_assignments[path] = 'test'
    
    # Process images
    print("Processing images and creating LR pairs...")
    for img_path in tqdm(image_paths):
        # Load HR image
        hr_image = np.array(Image.open(img_path).convert('RGB'))
        
        # Create LR pair
        lr1, lr2 = create_lr_pair(hr_image, scale=scale, blur_sigma=blur_sigma)
        
        # Determine split and save
        split = split_assignments[img_path]
        img_name = os.path.basename(img_path).replace('.tif', '.png')
        
        # Save images
        Image.fromarray(hr_image).save(
            os.path.join(dataset_dir, split, 'hr', img_name)
        )
        Image.fromarray(lr1).save(
            os.path.join(dataset_dir, split, 'lr1', img_name)
        )
        Image.fromarray(lr2).save(
            os.path.join(dataset_dir, split, 'lr2', img_name)
        )
    
    # Print summary
    print("\nDataset preparation complete!")
    print(f"  Train: {n_train} images")
    print(f"  Val: {n_val} images")
    print(f"  Test: {n_total - n_train - n_val} images")
    print(f"  Output directory: {dataset_dir}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Prepare UC Merced dataset for Dual-SR")
    parser.add_argument("--dataset_dir", type=str, default="dataset",
                        help="Output directory for processed dataset")
    parser.add_argument("--download_dir", type=str, default="downloads",
                        help="Directory for downloaded files")
    parser.add_argument("--train_split", type=float, default=0.70)
    parser.add_argument("--val_split", type=float, default=0.15)
    parser.add_argument("--test_split", type=float, default=0.15)
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--blur_sigma", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=42)
    
    args = parser.parse_args()
    
    prepare_uc_merced_dataset(
        dataset_dir=args.dataset_dir,
        download_dir=args.download_dir,
        train_split=args.train_split,
        val_split=args.val_split,
        test_split=args.test_split,
        scale=args.scale,
        blur_sigma=args.blur_sigma,
        seed=args.seed
    )
