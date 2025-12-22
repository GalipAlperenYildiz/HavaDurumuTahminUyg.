"""
Model definitions for weather classification
"""
import torch
import torch.nn as nn
import torchvision.models as models
import ssl
import urllib.request

# Fix SSL context for downloading pretrained weights
ssl._create_default_https_context = ssl._create_unverified_context


def get_model(model_name: str, num_classes: int = 5, pretrained: bool = True) -> nn.Module:
    """
    Get a model by name.
    
    Args:
        model_name: 'resnet18', 'resnet34', 'efficientnet_b0'
        num_classes: Number of output classes
        pretrained: Whether to use pretrained weights
    
    Returns:
        Model instance
    """
    # Use new weights API for torchvision >= 0.13
    try:
        if model_name == "resnet18":
            if pretrained:
                model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            else:
                model = models.resnet18(weights=None)
            num_features = model.fc.in_features
            model.fc = nn.Linear(num_features, num_classes)
        
        elif model_name == "resnet34":
            if pretrained:
                model = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
            else:
                model = models.resnet34(weights=None)
            num_features = model.fc.in_features
            model.fc = nn.Linear(num_features, num_classes)
        
        elif model_name == "efficientnet_b0":
            if pretrained:
                model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
            else:
                model = models.efficientnet_b0(weights=None)
            num_features = model.classifier[1].in_features
            model.classifier[1] = nn.Linear(num_features, num_classes)
        
        else:
            raise ValueError(f"Unknown model: {model_name}")
    except (AttributeError, TypeError):
        # Fallback to old API for older torchvision versions
        if model_name == "resnet18":
            model = models.resnet18(pretrained=pretrained)
            num_features = model.fc.in_features
            model.fc = nn.Linear(num_features, num_classes)
        
        elif model_name == "resnet34":
            model = models.resnet34(pretrained=pretrained)
            num_features = model.fc.in_features
            model.fc = nn.Linear(num_features, num_classes)
        
        elif model_name == "efficientnet_b0":
            model = models.efficientnet_b0(pretrained=pretrained)
            num_features = model.classifier[1].in_features
            model.classifier[1] = nn.Linear(num_features, num_classes)
        
        else:
            raise ValueError(f"Unknown model: {model_name}")
    
    return model


def get_device(device_str: str = "auto") -> torch.device:
    """
    Get the appropriate device.
    
    Args:
        device_str: 'auto', 'cpu', 'mps', or 'cuda'
    
    Returns:
        torch.device
    """
    if device_str == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        elif torch.cuda.is_available():
            return torch.device("cuda")
        else:
            return torch.device("cpu")
    else:
        return torch.device(device_str)
