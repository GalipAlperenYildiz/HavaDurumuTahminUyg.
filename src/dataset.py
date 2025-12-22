"""
PyTorch Dataset for weather classification
"""
import json
from pathlib import Path
from typing import Tuple, Optional, List
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms


class WeatherDataset(Dataset):
    """Dataset for weather classification"""
    
    def __init__(
        self,
        split_file: str,
        split_name: str = "train",
        image_size: Tuple[int, int] = (224, 224),
        augment: bool = False,
        augmentation_config: Optional[dict] = None
    ):
        """
        Args:
            split_file: Path to JSON file with split information
            split_name: 'train', 'val', or 'test'
            image_size: Target image size (height, width)
            augment: Whether to apply augmentation
            augmentation_config: Augmentation configuration dict
        """
        self.split_name = split_name
        self.image_size = image_size
        self.augment = augment and (split_name == "train")
        
        # Load split data
        with open(split_file, 'r') as f:
            split_data = json.load(f)
        
        self.samples = split_data[split_name]
        
        # Setup transforms
        self.transform = self._get_transforms(augmentation_config)
    
    def _get_transforms(self, aug_config: Optional[dict]) -> transforms.Compose:
        """Get image transforms"""
        transform_list = []
        
        if self.augment and aug_config:
            # Training augmentations
            if aug_config.get("random_crop", False):
                transform_list.append(transforms.RandomResizedCrop(
                    self.image_size,
                    scale=(0.8, 1.0)
                ))
            else:
                transform_list.append(transforms.Resize(self.image_size))
            
            # Random rotation
            if aug_config.get("random_rotation"):
                transform_list.append(transforms.RandomRotation(
                    degrees=aug_config["random_rotation"]
                ))
            
            if aug_config.get("horizontal_flip", 0) > 0:
                transform_list.append(transforms.RandomHorizontalFlip(
                    p=aug_config["horizontal_flip"]
                ))
            
            # RandAugment (if available and enabled)
            if aug_config.get("rand_augment", False):
                try:
                    from torchvision.transforms import RandAugment
                    transform_list.append(RandAugment(num_ops=2, magnitude=9))
                except ImportError:
                    # Fallback to TrivialAugment if RandAugment not available
                    try:
                        from torchvision.transforms import TrivialAugmentWide
                        transform_list.append(TrivialAugmentWide())
                    except ImportError:
                        pass  # Skip if not available
            
            if "color_jitter" in aug_config:
                cj = aug_config["color_jitter"]
                transform_list.append(transforms.ColorJitter(
                    brightness=cj.get("brightness", 0),
                    contrast=cj.get("contrast", 0),
                    saturation=cj.get("saturation", 0),
                    hue=cj.get("hue", 0)
                ))
        else:
            # Validation/Test: just resize and normalize
            transform_list.append(transforms.Resize(self.image_size))
        
        # Common transforms
        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        return transforms.Compose(transform_list)
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Returns:
            image: Tensor of shape (C, H, W)
            label: Integer class label
        """
        image_path, label = self.samples[idx]
        
        # Load image
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f"Error loading {image_path}: {e}")
            # Return a black image as fallback
            image = Image.new('RGB', self.image_size, color=(0, 0, 0))
        
        # Apply transforms
        image = self.transform(image)
        
        return image, label


def get_data_loaders(
    split_file: str,
    batch_size: int = 32,
    image_size: Tuple[int, int] = (224, 224),
    num_workers: int = 4,
    augmentation_config: Optional[dict] = None
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """
    Create train, val, and test data loaders.
    
    Returns:
        train_loader, val_loader, test_loader
    """
    train_dataset = WeatherDataset(
        split_file=split_file,
        split_name="train",
        image_size=image_size,
        augment=True,
        augmentation_config=augmentation_config
    )
    
    val_dataset = WeatherDataset(
        split_file=split_file,
        split_name="val",
        image_size=image_size,
        augment=False
    )
    
    test_dataset = WeatherDataset(
        split_file=split_file,
        split_name="test",
        image_size=image_size,
        augment=False
    )
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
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
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader

