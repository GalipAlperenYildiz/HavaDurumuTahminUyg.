"""
Inference script for weather classification
"""
import argparse
import json
from pathlib import Path
import torch
from PIL import Image
import torchvision.transforms as transforms
import pandas as pd

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

from models import get_model, get_device

# Doğru dataset mapping: 0=cloudy, 1=sunny, 2=rainy, 3=snowy, 4=foggy
CORRECT_CLASS_NAMES = ["cloudy", "sunny", "rainy", "snowy", "foggy"]


def load_model(checkpoint_path: str, device):
    """Load model from checkpoint"""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint['config']
    
    model = get_model(
        model_name=config['model']['name'],
        num_classes=config['model']['num_classes'],
        pretrained=False
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    # Doğru dataset mapping: 0=cloudy, 1=sunny, 2=rainy, 3=snowy, 4=foggy
    # Model'in output index'leri dataset klasör numaralarına karşılık geliyor
    config['data']['classes'] = CORRECT_CLASS_NAMES
    
    return model, config


def preprocess_image(image_path_or_image, image_size=(224, 224)):
    """
    Preprocess a single image
    
    Args:
        image_path_or_image: Path to image file or PIL Image object
        image_size: Target image size
    """
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    if isinstance(image_path_or_image, str):
        image = Image.open(image_path_or_image).convert('RGB')
    else:
        # Assume it's a PIL Image
        image = image_path_or_image.convert('RGB')
    
    image_tensor = transform(image).unsqueeze(0)  # Add batch dimension
    
    return image_tensor


def predict_single_image(model, image_path: str, device, class_names):
    """Predict class for a single image"""
    image_tensor = preprocess_image(image_path)
    image_tensor = image_tensor.to(device)
    
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
    
    predicted_class = class_names[predicted.item()]
    confidence_score = confidence.item()
    
    # Get all class probabilities
    probs_dict = {
        class_names[i]: probabilities[0][i].item()
        for i in range(len(class_names))
    }
    
    return predicted_class, confidence_score, probs_dict


def infer_image(image_path: str, checkpoint_path: str = "models/best_model.pth"):
    """Inference on a single image"""
    device = get_device("auto")
    
    # Load model
    model, config = load_model(checkpoint_path, device)
    class_names = config['data']['classes']
    
    # Predict
    predicted_class, confidence, probs = predict_single_image(
        model, image_path, device, class_names
    )
    
    print(f"\nImage: {image_path}")
    print(f"Predicted: {predicted_class} (confidence: {confidence:.4f})")
    print("\nAll class probabilities:")
    for class_name, prob in sorted(probs.items(), key=lambda x: x[1], reverse=True):
        print(f"  {class_name}: {prob:.4f}")
    
    return predicted_class, confidence, probs


def infer_folder(folder_path: str, checkpoint_path: str = "models/best_model.pth", 
                 output_csv: str = "predictions.csv"):
    """Inference on all images in a folder"""
    device = get_device("auto")
    
    # Load model
    model, config = load_model(checkpoint_path, device)
    class_names = config['data']['classes']
    
    # Find all images
    folder = Path(folder_path)
    image_extensions = ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']
    image_files = []
    for ext in image_extensions:
        image_files.extend(folder.glob(f"*{ext}"))
        image_files.extend(folder.glob(f"**/*{ext}"))
    
    print(f"Found {len(image_files)} images")
    
    # Predict all images
    results = []
    for image_path in image_files:
        try:
            predicted_class, confidence, probs = predict_single_image(
                model, str(image_path), device, class_names
            )
            results.append({
                'image_path': str(image_path),
                'predicted_class': predicted_class,
                'confidence': confidence,
                **{f'prob_{cls}': probs[cls] for cls in class_names}
            })
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            continue
    
    # Save to CSV
    df = pd.DataFrame(results)
    df.to_csv(output_csv, index=False)
    print(f"\nPredictions saved to {output_csv}")
    
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inference for weather classification")
    parser.add_argument("--image", type=str, help="Path to single image")
    parser.add_argument("--folder", type=str, help="Path to folder with images")
    parser.add_argument("--checkpoint", type=str, default="models/best_model.pth",
                        help="Path to model checkpoint")
    parser.add_argument("--output", type=str, default="predictions.csv",
                        help="Output CSV file for folder inference")
    
    args = parser.parse_args()
    
    if args.image:
        infer_image(args.image, args.checkpoint)
    elif args.folder:
        infer_folder(args.folder, args.checkpoint, args.output)
    else:
        print("Please provide either --image or --folder argument")

