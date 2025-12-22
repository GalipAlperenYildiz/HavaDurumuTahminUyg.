"""
Compare different model results
"""
import json
from pathlib import Path
import pandas as pd

def compare_models(reports_dir="reports"):
    """Compare metrics from different models"""
    reports_path = Path(reports_dir)
    
    # Find all test metrics files
    metrics_files = list(reports_path.glob("*_test_metrics.json"))
    
    if not metrics_files:
        print("No metrics files found!")
        return
    
    results = []
    
    for metrics_file in metrics_files:
        with open(metrics_file, 'r') as f:
            metrics = json.load(f)
        
        model_name = metrics_file.stem.replace("_test_metrics", "")
        
        results.append({
            "Model": model_name,
            "Accuracy": f"{metrics['overall']['accuracy']:.4f}",
            "Macro F1": f"{metrics['overall']['macro_f1']:.4f}",
            "Macro Precision": f"{metrics['overall']['macro_precision']:.4f}",
            "Macro Recall": f"{metrics['overall']['macro_recall']:.4f}",
        })
    
    # Create DataFrame and sort by accuracy
    df = pd.DataFrame(results)
    df = df.sort_values("Accuracy", ascending=False)
    
    print("=" * 80)
    print("MODEL COMPARISON")
    print("=" * 80)
    print(df.to_string(index=False))
    print("=" * 80)
    
    # Save to CSV
    output_file = reports_path / "model_comparison.csv"
    df.to_csv(output_file, index=False)
    print(f"\nComparison saved to: {output_file}")
    
    return df

if __name__ == "__main__":
    compare_models()

