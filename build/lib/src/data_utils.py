"""
Data utilities for weather classification
"""
import os
import json
import shutil
from pathlib import Path
from typing import List, Tuple, Dict
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm


def validate_images(data_dir: str, class_dirs: List[str]) -> Dict[str, List[str]]:
    """
    Validate images in each class directory.
    Returns dict with valid and invalid image paths per class.
    """
    results = {}
    
    for class_dir in class_dirs:
        class_path = Path(data_dir) / class_dir
        if not class_path.exists():
            print(f"Warning: {class_path} does not exist")
            continue
            
        valid_images = []
        invalid_images = []
        
        image_files = list(class_path.glob("*.jpg")) + list(class_path.glob("*.jpeg")) + list(class_path.glob("*.png"))
        
        for img_path in tqdm(image_files, desc=f"Validating {class_dir}"):
            try:
                img = Image.open(img_path)
                img.verify()
                # Try to load again to check if it's actually readable
                img = Image.open(img_path)
                img.load()
                valid_images.append(str(img_path))
            except Exception as e:
                invalid_images.append(str(img_path))
                print(f"Invalid image {img_path}: {e}")
        
        results[class_dir] = {
            "valid": valid_images,
            "invalid": invalid_images
        }
        print(f"Class {class_dir}: {len(valid_images)} valid, {len(invalid_images)} invalid")
    
    return results


def create_stratified_split(
    data_dir: str,
    output_dir: str,
    split_ratios: List[float] = [0.7, 0.15, 0.15],
    seed: int = 42
) -> Dict[str, List[str]]:
    """
    Create stratified train/val/test split and save split information.
    
    Args:
        data_dir: Root directory with class subdirectories (0, 1, 2, 3, 4)
        output_dir: Directory to save split JSON file
        split_ratios: [train, val, test] ratios
        seed: Random seed
    
    Returns:
        Dictionary with 'train', 'val', 'test' keys containing lists of (image_path, label) tuples
    """
    assert abs(sum(split_ratios) - 1.0) < 1e-6, "Split ratios must sum to 1.0"
    
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Collect all images with their labels
    all_images = []
    all_labels = []
    
    class_dirs = sorted([d for d in os.listdir(data_dir) if (data_dir / d).is_dir()])
    
    for class_idx, class_dir in enumerate(class_dirs):
        class_path = data_dir / class_dir
        image_files = list(class_path.glob("*.jpg")) + list(class_path.glob("*.jpeg")) + list(class_path.glob("*.png"))
        
        for img_path in image_files:
            # Validate image
            try:
                img = Image.open(img_path)
                img.verify()
                img = Image.open(img_path)
                img.load()
                all_images.append(str(img_path))
                all_labels.append(class_idx)
            except Exception as e:
                print(f"Skipping invalid image {img_path}: {e}")
                continue
    
    print(f"Total valid images: {len(all_images)}")
    print(f"Class distribution: {np.bincount(all_labels)}")
    
    # First split: train vs (val+test)
    train_ratio = split_ratios[0]
    val_test_ratio = split_ratios[1] + split_ratios[2]
    
    X_train, X_temp, y_train, y_temp = train_test_split(
        all_images, all_labels,
        test_size=val_test_ratio,
        random_state=seed,
        stratify=all_labels
    )
    
    # Second split: val vs test
    val_ratio = split_ratios[1] / val_test_ratio
    
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=(1 - val_ratio),
        random_state=seed,
        stratify=y_temp
    )
    
    # Create split dictionary
    split_dict = {
        "train": [(img, label) for img, label in zip(X_train, y_train)],
        "val": [(img, label) for img, label in zip(X_val, y_val)],
        "test": [(img, label) for img, label in zip(X_test, y_test)]
    }
    
    # Save split to JSON
    split_file = output_dir / "data_split.json"
    with open(split_file, 'w') as f:
        json.dump(split_dict, f, indent=2)
    
    print(f"\nSplit created:")
    print(f"  Train: {len(X_train)} images")
    print(f"  Val: {len(X_val)} images")
    print(f"  Test: {len(X_test)} images")
    print(f"  Split saved to: {split_file}")
    
    # Print class distribution per split
    print("\nClass distribution:")
    for split_name, split_data in split_dict.items():
        labels = [label for _, label in split_data]
        print(f"  {split_name}: {np.bincount(labels)}")
    
    return split_dict


if __name__ == "__main__":
    # Test data validation and split
    data_dir = "../Weather-Detection-Using-Images-master/Data"
    output_dir = "data"
    
    print("Validating images...")
    class_dirs = ["0", "1", "2", "3", "4"]
    validation_results = validate_images(data_dir, class_dirs)
    
    print("\nCreating stratified split...")
    split_dict = create_stratified_split(
        data_dir=data_dir,
        output_dir=output_dir,
        split_ratios=[0.7, 0.15, 0.15],
        seed=42
    )

