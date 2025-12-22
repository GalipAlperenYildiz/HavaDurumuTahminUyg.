"""
Error analysis: Save misclassified examples
"""
import argparse
import json
from pathlib import Path
import torch
import shutil
from PIL import Image
import torchvision.transforms as transforms

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

from models import get_model, get_device
from dataset import WeatherDataset


def analyze_errors(
    split_file: str,
    checkpoint_path: str,
    output_dir: str = "reports/error_analysis",
    num_samples: int = 50
):
    """
    Analyze and save misclassified examples.
    
    Args:
        split_file: Path to data split JSON
        checkpoint_path: Path to model checkpoint
        output_dir: Directory to save misclassified images
        num_samples: Maximum number of misclassified samples to save per class
    """
    device = get_device("auto")
    
    # Load model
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
    
    class_names = config['data']['classes']
    
    # Load test dataset
    test_dataset = WeatherDataset(
        split_file=split_file,
        split_name="test",
        image_size=tuple(config['data']['image_size']),
        augment=False
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False
    )
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Track misclassified samples
    misclassified = {class_name: [] for class_name in class_names}
    
    print("Analyzing errors...")
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(test_loader):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            # Find misclassified
            incorrect = (predicted != labels).cpu().numpy()
            
            for i in range(len(labels)):
                if incorrect[i]:
                    true_label = labels[i].item()
                    pred_label = predicted[i].item()
                    true_class = class_names[true_label]
                    pred_class = class_names[pred_label]
                    
                    if len(misclassified[true_class]) < num_samples:
                        image_path, _ = test_dataset.samples[batch_idx * test_loader.batch_size + i]
                        misclassified[true_class].append({
                            "image_path": image_path,
                            "true_class": true_class,
                            "predicted_class": pred_class,
                            "true_label": int(true_label),
                            "predicted_label": int(pred_label)
                        })
    
    # Save misclassified images
    print(f"\nSaving misclassified examples to {output_path}...")
    
    for true_class, samples in misclassified.items():
        if not samples:
            continue
        
        class_dir = output_path / true_class
        class_dir.mkdir(exist_ok=True)
        
        print(f"  {true_class}: {len(samples)} samples")
        
        for idx, sample in enumerate(samples):
            src_path = Path(sample["image_path"])
            dst_name = f"{idx:03d}_true_{sample['true_class']}_pred_{sample['predicted_class']}{src_path.suffix}"
            dst_path = class_dir / dst_name
            
            try:
                shutil.copy2(src_path, dst_path)
            except Exception as e:
                print(f"    Error copying {src_path}: {e}")
    
    # Save summary JSON
    summary = {
        class_name: len(samples) for class_name, samples in misclassified.items()
    }
    
    with open(output_path / "error_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nError analysis complete!")
    print(f"Total misclassified samples saved: {sum(summary.values())}")
    print(f"Summary saved to {output_path / 'error_summary.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Error analysis for weather classification")
    parser.add_argument("--split-file", type=str, default="data/data_split.json",
                        help="Path to data split JSON")
    parser.add_argument("--checkpoint", type=str, default="models/best_model.pth",
                        help="Path to model checkpoint")
    parser.add_argument("--output-dir", type=str, default="reports/error_analysis",
                        help="Output directory for misclassified images")
    parser.add_argument("--num-samples", type=int, default=50,
                        help="Maximum number of samples to save per class")
    
    args = parser.parse_args()
    
    analyze_errors(
        split_file=args.split_file,
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        num_samples=args.num_samples
    )

