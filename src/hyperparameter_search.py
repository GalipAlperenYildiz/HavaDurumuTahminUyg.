"""
Simple hyperparameter search script
"""
import argparse
import yaml
from pathlib import Path
import subprocess
import json

def run_training(config_path, output_suffix):
    """Run training with given config"""
    print(f"\n{'='*60}")
    print(f"Training with config: {config_path}")
    print(f"{'='*60}\n")
    
    result = subprocess.run(
        ["python3", "-m", "src.train", "--config", config_path],
        capture_output=True,
        text=True
    )
    
    if result.returncode == 0:
        print("Training completed successfully!")
        return True
    else:
        print(f"Training failed: {result.stderr}")
        return False

def hyperparameter_search(base_config_path, search_space):
    """
    Perform hyperparameter search
    
    Args:
        base_config_path: Path to base config file
        search_space: Dict of hyperparameters to search
            Example: {
                'training.learning_rate': [0.0001, 0.0003, 0.001],
                'training.weight_decay': [0.001, 0.01, 0.1]
            }
    """
    base_config_path = Path(base_config_path)
    
    # Load base config
    with open(base_config_path, 'r') as f:
        base_config = yaml.safe_load(f)
    
    results = []
    config_dir = base_config_path.parent
    search_dir = config_dir / "hyperparameter_search"
    search_dir.mkdir(exist_ok=True)
    
    # Generate all combinations
    import itertools
    
    keys = list(search_space.keys())
    values = list(search_space.values())
    combinations = list(itertools.product(*values))
    
    print(f"Total combinations to test: {len(combinations)}")
    
    for idx, combo in enumerate(combinations):
        # Create new config
        config = base_config.copy()
        
        # Set hyperparameters
        for key, value in zip(keys, combo):
            keys_parts = key.split('.')
            if len(keys_parts) == 2:
                config[keys_parts[0]][keys_parts[1]] = value
            elif len(keys_parts) == 3:
                config[keys_parts[0]][keys_parts[1]][keys_parts[2]] = value
        
        # Save config
        config_name = f"hp_search_{idx:03d}"
        for key, value in zip(keys, combo):
            short_key = key.split('.')[-1]
            config_name += f"_{short_key}_{value}"
        
        config_file = search_dir / f"{config_name}.yaml"
        with open(config_file, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
        
        print(f"\n[{idx+1}/{len(combinations)}] Testing: {config_name}")
        print(f"  Config: {config_file}")
        
        # Run training
        success = run_training(str(config_file), config_name)
        
        if success:
            # Read results
            model_name = config['model']['name']
            pretrained_str = "pretrained" if config['model']['pretrained'] else "from_scratch"
            metrics_file = Path("reports") / f"{model_name}_{pretrained_str}_test_metrics.json"
            
            if metrics_file.exists():
                with open(metrics_file, 'r') as f:
                    metrics = json.load(f)
                
                result = {
                    'config': config_name,
                    'accuracy': metrics['overall']['accuracy'],
                    'macro_f1': metrics['overall']['macro_f1'],
                }
                result.update({key.split('.')[-1]: value for key, value in zip(keys, combo)})
                results.append(result)
    
    # Save results
    import pandas as pd
    df = pd.DataFrame(results)
    if not df.empty:
        df = df.sort_values('accuracy', ascending=False)
        results_file = search_dir / "hyperparameter_search_results.csv"
        df.to_csv(results_file, index=False)
        
        print(f"\n{'='*60}")
        print("HYPERPARAMETER SEARCH RESULTS")
        print(f"{'='*60}")
        print(df.to_string(index=False))
        print(f"\nResults saved to: {results_file}")
    
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hyperparameter search")
    parser.add_argument("--base-config", type=str, default="configs/efficientnet_b0.yaml",
                        help="Base config file")
    parser.add_argument("--lr", nargs="+", type=float, default=[0.0001, 0.0003, 0.001],
                        help="Learning rates to test")
    parser.add_argument("--weight-decay", nargs="+", type=float, default=[0.001, 0.01, 0.1],
                        help="Weight decay values to test")
    
    args = parser.parse_args()
    
    search_space = {
        'training.learning_rate': args.lr,
        'training.weight_decay': args.weight_decay,
    }
    
    print("WARNING: This will run multiple training sessions!")
    print(f"Total combinations: {len(args.lr) * len(args.weight_decay)}")
    response = input("Continue? (yes/no): ")
    
    if response.lower() == 'yes':
        hyperparameter_search(args.base_config, search_space)
    else:
        print("Cancelled.")

