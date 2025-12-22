"""
Helper script to download pretrained weights manually if SSL issues occur
"""
import ssl
import urllib.request
import os
from pathlib import Path

# Disable SSL verification (only for downloading weights, not recommended for production)
ssl._create_default_https_context = ssl._create_unverified_context

def download_resnet18():
    """Download ResNet18 weights manually"""
    url = "https://download.pytorch.org/models/resnet18-f37072fd.pth"
    cache_dir = Path.home() / ".cache" / "torch" / "hub" / "checkpoints"
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    filename = cache_dir / "resnet18-f37072fd.pth"
    
    if filename.exists():
        print(f"ResNet18 weights already exist at {filename}")
        return
    
    print(f"Downloading ResNet18 weights to {filename}...")
    urllib.request.urlretrieve(url, filename)
    print("Download complete!")

def download_efficientnet_b0():
    """Download EfficientNet-B0 weights manually"""
    url = "https://download.pytorch.org/models/efficientnet_b0_rwightman-3dd342df.pth"
    cache_dir = Path.home() / ".cache" / "torch" / "hub" / "checkpoints"
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    filename = cache_dir / "efficientnet_b0_rwightman-3dd342df.pth"
    
    if filename.exists():
        print(f"EfficientNet-B0 weights already exist at {filename}")
        return
    
    print(f"Downloading EfficientNet-B0 weights to {filename}...")
    try:
        urllib.request.urlretrieve(url, filename)
        print("Download complete!")
    except Exception as e:
        print(f"Error downloading EfficientNet-B0 weights: {e}")
        print("Will try to download during model loading...")

if __name__ == "__main__":
    print("Downloading pretrained weights...")
    download_resnet18()
    print()
    download_efficientnet_b0()
