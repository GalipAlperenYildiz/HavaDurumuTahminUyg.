"""
Benchmark inference performance
"""
import argparse
import time
import torch
from pathlib import Path
import sys
from PIL import Image
import numpy as np

sys.path.append(str(Path(__file__).parent))

from models import get_model, get_device
from infer import preprocess_image


def benchmark_single_image(model, device, num_runs=100, warmup=10):
    """Benchmark single image inference"""
    print(f"Benchmarking single image inference...")
    print(f"  Device: {device}")
    print(f"  Warmup runs: {warmup}")
    print(f"  Test runs: {num_runs}")
    
    # Create dummy input
    dummy_image = Image.new('RGB', (224, 224), color=(128, 128, 128))
    image_tensor = preprocess_image(dummy_image, image_size=(224, 224))
    image_tensor = image_tensor.to(device)
    
    model.eval()
    
    # Warmup
    print("  Warming up...")
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(image_tensor)
    
    # Synchronize if using GPU
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elif device.type == 'mps':
        torch.mps.synchronize()
    
    # Benchmark
    print("  Running benchmark...")
    times = []
    
    with torch.no_grad():
        for i in range(num_runs):
            start = time.time()
            _ = model(image_tensor)
            
            if device.type == 'cuda':
                torch.cuda.synchronize()
            elif device.type == 'mps':
                torch.mps.synchronize()
            
            end = time.time()
            times.append((end - start) * 1000)  # Convert to ms
    
    times = np.array(times)
    
    print(f"\n  Results:")
    print(f"    Mean latency: {times.mean():.2f} ms")
    print(f"    Median latency: {np.median(times):.2f} ms")
    print(f"    Min latency: {times.min():.2f} ms")
    print(f"    Max latency: {times.max():.2f} ms")
    print(f"    Std deviation: {times.std():.2f} ms")
    print(f"    Throughput: {1000 / times.mean():.2f} images/sec")
    
    return {
        'mean': times.mean(),
        'median': np.median(times),
        'min': times.min(),
        'max': times.max(),
        'std': times.std(),
        'throughput': 1000 / times.mean()
    }


def benchmark_batch(model, device, batch_sizes=[1, 4, 8, 16, 32], num_runs=50):
    """Benchmark batch inference"""
    print(f"\nBenchmarking batch inference...")
    print(f"  Batch sizes: {batch_sizes}")
    print(f"  Runs per batch size: {num_runs}")
    
    results = {}
    
    for batch_size in batch_sizes:
        print(f"\n  Batch size: {batch_size}")
        
        # Create dummy batch
        dummy_image = Image.new('RGB', (224, 224), color=(128, 128, 128))
        image_tensor = preprocess_image(dummy_image, image_size=(224, 224))
        batch = image_tensor.repeat(batch_size, 1, 1, 1).to(device)
        
        model.eval()
        
        # Warmup
        with torch.no_grad():
            for _ in range(5):
                _ = model(batch)
        
        # Synchronize
        if device.type == 'cuda':
            torch.cuda.synchronize()
        elif device.type == 'mps':
            torch.mps.synchronize()
        
        # Benchmark
        times = []
        with torch.no_grad():
            for _ in range(num_runs):
                start = time.time()
                _ = model(batch)
                
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                elif device.type == 'mps':
                    torch.mps.synchronize()
                
                end = time.time()
                times.append((end - start) * 1000)
        
        times = np.array(times)
        per_image_time = times / batch_size
        
        print(f"    Mean latency: {times.mean():.2f} ms (total)")
        print(f"    Mean per image: {per_image_time.mean():.2f} ms")
        print(f"    Throughput: {(batch_size * 1000) / times.mean():.2f} images/sec")
        
        results[batch_size] = {
            'total_mean': times.mean(),
            'per_image_mean': per_image_time.mean(),
            'throughput': (batch_size * 1000) / times.mean()
        }
    
    return results


def benchmark(checkpoint_path, single=True, batch=True):
    """Run full benchmark"""
    device = get_device("auto")
    
    # Load model
    print(f"Loading model: {checkpoint_path}")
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
    
    print(f"Model: {config['model']['name']}")
    print(f"Device: {device}\n")
    
    results = {}
    
    if single:
        results['single'] = benchmark_single_image(model, device)
    
    if batch:
        results['batch'] = benchmark_batch(model, device)
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark model inference")
    parser.add_argument("--checkpoint", type=str, default="models/best_efficientnet_b0_pretrained.pth",
                        help="Path to model checkpoint")
    parser.add_argument("--single", action="store_true", default=True,
                        help="Benchmark single image inference")
    parser.add_argument("--batch", action="store_true", default=True,
                        help="Benchmark batch inference")
    
    args = parser.parse_args()
    
    benchmark(args.checkpoint, args.single, args.batch)

