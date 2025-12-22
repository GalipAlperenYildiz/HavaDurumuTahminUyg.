"""
Training script for weather classification
"""
import argparse
import json
import yaml
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import numpy as np

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

from models import get_model, get_device
from dataset import get_data_loaders
from metrics import calculate_metrics, save_confusion_matrix


def train_epoch(model, train_loader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc="Training")
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Statistics
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        pbar.set_postfix({
            'loss': f'{running_loss / len(pbar):.4f}',
            'acc': f'{100 * correct / total:.2f}%'
        })
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100 * correct / total
    
    return epoch_loss, epoch_acc


def validate(model, val_loader, criterion, device):
    """Validate the model"""
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Validating"):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    epoch_loss = running_loss / len(val_loader)
    epoch_acc = 100 * np.mean(np.array(all_preds) == np.array(all_labels))
    
    return epoch_loss, epoch_acc, all_preds, all_labels


def train(config_path: str):
    """Main training function"""
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Set random seed
    seed = config.get('seed', 42)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    
    # Device
    device = get_device(config.get('device', 'auto'))
    print(f"Using device: {device}")
    
    # Data loaders
    split_file = Path("data/data_split.json")
    if not split_file.exists():
        raise FileNotFoundError(f"Split file not found: {split_file}. Run data_utils.py first.")
    
    train_loader, val_loader, test_loader = get_data_loaders(
        split_file=str(split_file),
        batch_size=config['training']['batch_size'],
        image_size=tuple(config['data']['image_size']),
        num_workers=2,  # Adjust based on system
        augmentation_config=config.get('augmentation', {}).get('train', {})
    )
    
    # Model
    model = get_model(
        model_name=config['model']['name'],
        num_classes=config['model']['num_classes'],
        pretrained=config['model']['pretrained']
    )
    model = model.to(device)
    
    # Loss and optimizer
    label_smoothing = config['training'].get('label_smoothing', 0.0)
    if label_smoothing > 0:
        criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        print(f"Using label smoothing: {label_smoothing}")
    else:
        criterion = nn.CrossEntropyLoss()
    
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config['training']['learning_rate'],
        weight_decay=config['training'].get('weight_decay', 0.01)
    )
    
    scheduler = None
    if config['training'].get('scheduler') == 'cosine':
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=config['training']['num_epochs']
        )
    
    # Training loop
    num_epochs = config['training']['num_epochs']
    best_val_acc = 0.0
    best_val_loss = float('inf')
    patience = config['training'].get('early_stopping', {}).get('patience', 10)
    patience_counter = 0
    min_delta = config['training'].get('early_stopping', {}).get('min_delta', 0.001)
    
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    model_dir = Path(config['output']['model_dir'])
    model_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nStarting training for {num_epochs} epochs...")
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # Validate
        val_loss, val_acc, val_preds, val_labels = validate(model, val_loader, criterion, device)
        
        # Update scheduler
        if scheduler:
            scheduler.step()
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
        # Save best model
        is_best = val_acc > best_val_acc
        if is_best:
            best_val_acc = val_acc
            best_val_loss = val_loss
            patience_counter = 0
            
            # Save checkpoint with model name
            model_name = config['model']['name']
            pretrained_str = "pretrained" if config['model']['pretrained'] else "from_scratch"
            checkpoint_name = f'best_{model_name}_{pretrained_str}.pth'
            
            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_loss': val_loss,
                'config': config
            }
            torch.save(checkpoint, model_dir / checkpoint_name)
            print(f"Saved best model: {checkpoint_name} (Val Acc: {val_acc:.2f}%)")
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break
    
    # Final evaluation on test set
    print("\n" + "="*50)
    print("Evaluating on test set...")
    test_loss, test_acc, test_preds, test_labels = validate(model, test_loader, criterion, device)
    print(f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%")
    
    # Calculate detailed metrics
    class_names = config['data']['classes']
    metrics = calculate_metrics(test_labels, test_preds, class_names)
    
    # Save metrics with model name prefix
    report_dir = Path(config['output']['report_dir'])
    report_dir.mkdir(parents=True, exist_ok=True)
    
    model_name = config['model']['name']
    pretrained_str = "pretrained" if config['model']['pretrained'] else "from_scratch"
    report_prefix = f"{model_name}_{pretrained_str}"
    
    with open(report_dir / f'{report_prefix}_test_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    
    # Save confusion matrix
    save_confusion_matrix(
        test_labels, test_preds, class_names,
        save_path=report_dir / f'{report_prefix}_confusion_matrix.png'
    )
    
    # Save training history
    with open(report_dir / f'{report_prefix}_training_history.json', 'w') as f:
        json.dump(history, f, indent=2)
    
    print(f"\nResults saved to {report_dir}")
    print("Training completed!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train weather classification model")
    parser.add_argument("--config", type=str, default="configs/baseline.yaml",
                        help="Path to config file")
    args = parser.parse_args()
    
    train(args.config)

