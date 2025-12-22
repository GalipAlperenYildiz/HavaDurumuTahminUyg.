"""
Export trained model to TorchScript and ONNX formats
"""
import argparse
import torch
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent))

from models import get_model, get_device


def export_torchscript(model, example_input, output_path):
    """Export model to TorchScript"""
    print(f"Exporting to TorchScript: {output_path}")
    
    try:
        # Trace the model
        traced_model = torch.jit.trace(model, example_input)
        traced_model.save(str(output_path))
        print(f"✅ TorchScript model saved to {output_path}")
        return True
    except Exception as e:
        print(f"❌ TorchScript export failed: {e}")
        return False


def export_onnx(model, example_input, output_path, input_names=None, output_names=None):
    """Export model to ONNX"""
    print(f"Exporting to ONNX: {output_path}")
    
    try:
        import onnx
        import onnxruntime
    except ImportError:
        print("❌ ONNX export requires 'onnx' and 'onnxruntime' packages")
        print("   Install with: pip install onnx onnxruntime")
        return False
    
    if input_names is None:
        input_names = ['input']
    if output_names is None:
        output_names = ['output']
    
    try:
        torch.onnx.export(
            model,
            example_input,
            str(output_path),
            input_names=input_names,
            output_names=output_names,
            dynamic_axes={
                'input': {0: 'batch_size'},
                'output': {0: 'batch_size'}
            },
            opset_version=11,
            do_constant_folding=True
        )
        print(f"✅ ONNX model saved to {output_path}")
        return True
    except Exception as e:
        print(f"❌ ONNX export failed: {e}")
        return False


def export_model(checkpoint_path, output_dir="models/exported", formats=['torchscript', 'onnx']):
    """
    Export trained model to different formats
    
    Args:
        checkpoint_path: Path to model checkpoint
        output_dir: Directory to save exported models
        formats: List of formats to export ['torchscript', 'onnx']
    """
    device = get_device("cpu")  # Use CPU for export
    
    # Load checkpoint
    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint['config']
    
    # Create model
    model = get_model(
        model_name=config['model']['name'],
        num_classes=config['model']['num_classes'],
        pretrained=False
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    model = model.to(device)
    
    # Create example input
    image_size = tuple(config['data']['image_size'])
    example_input = torch.randn(1, 3, image_size[0], image_size[1]).to(device)
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    model_name = config['model']['name']
    pretrained_str = "pretrained" if config['model']['pretrained'] else "from_scratch"
    base_name = f"{model_name}_{pretrained_str}"
    
    results = {}
    
    # Export TorchScript
    if 'torchscript' in formats:
        ts_path = output_path / f"{base_name}.torchscript"
        results['torchscript'] = export_torchscript(model, example_input, ts_path)
    
    # Export ONNX
    if 'onnx' in formats:
        onnx_path = output_path / f"{base_name}.onnx"
        results['onnx'] = export_onnx(
            model, example_input, onnx_path,
            input_names=['image'],
            output_names=['weather_class']
        )
    
    print(f"\n{'='*60}")
    print("Export Summary")
    print(f"{'='*60}")
    for format_name, success in results.items():
        status = "✅ Success" if success else "❌ Failed"
        print(f"{format_name.upper()}: {status}")
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export trained model")
    parser.add_argument("--checkpoint", type=str, default="models/best_efficientnet_b0_pretrained.pth",
                        help="Path to model checkpoint")
    parser.add_argument("--output-dir", type=str, default="models/exported",
                        help="Output directory for exported models")
    parser.add_argument("--formats", nargs="+", default=['torchscript', 'onnx'],
                        choices=['torchscript', 'onnx'],
                        help="Formats to export")
    
    args = parser.parse_args()
    
    export_model(args.checkpoint, args.output_dir, args.formats)

