"""
Metrics and evaluation utilities
"""
import json
import numpy as np
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns


def calculate_metrics(y_true, y_pred, class_names):
    """
    Calculate comprehensive metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: List of class names
    
    Returns:
        Dictionary with metrics
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Overall metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )
    
    # Macro averages
    macro_precision = np.mean(precision)
    macro_recall = np.mean(recall)
    macro_f1 = np.mean(f1)
    
    # Weighted averages
    weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='weighted', zero_division=0
    )
    
    # Per-class metrics
    class_metrics = {}
    for i, class_name in enumerate(class_names):
        class_metrics[class_name] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i])
        }
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Find most confused pairs
    confused_pairs = []
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if i != j and cm[i, j] > 0:
                confused_pairs.append({
                    "true_class": class_names[i],
                    "predicted_class": class_names[j],
                    "count": int(cm[i, j])
                })
    confused_pairs.sort(key=lambda x: x["count"], reverse=True)
    
    metrics = {
        "overall": {
            "accuracy": float(accuracy),
            "macro_precision": float(macro_precision),
            "macro_recall": float(macro_recall),
            "macro_f1": float(macro_f1),
            "weighted_precision": float(weighted_precision),
            "weighted_recall": float(weighted_recall),
            "weighted_f1": float(weighted_f1)
        },
        "per_class": class_metrics,
        "confusion_matrix": cm.tolist(),
        "most_confused_pairs": confused_pairs[:10]  # Top 10
    }
    
    return metrics


def save_confusion_matrix(y_true, y_pred, class_names, save_path):
    """
    Save confusion matrix as a figure.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: List of class names
        save_path: Path to save the figure
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names
    )
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Confusion matrix saved to {save_path}")


def print_metrics_report(metrics):
    """Print a formatted metrics report"""
    print("\n" + "="*60)
    print("EVALUATION METRICS")
    print("="*60)
    
    overall = metrics["overall"]
    print(f"\nOverall Metrics:")
    print(f"  Accuracy:  {overall['accuracy']:.4f}")
    print(f"  Macro F1:  {overall['macro_f1']:.4f}")
    print(f"  Macro Precision: {overall['macro_precision']:.4f}")
    print(f"  Macro Recall:    {overall['macro_recall']:.4f}")
    
    print(f"\nPer-Class Metrics:")
    for class_name, class_metrics in metrics["per_class"].items():
        print(f"  {class_name}:")
        print(f"    Precision: {class_metrics['precision']:.4f}")
        print(f"    Recall:    {class_metrics['recall']:.4f}")
        print(f"    F1:        {class_metrics['f1']:.4f}")
        print(f"    Support:   {class_metrics['support']}")
    
    if metrics["most_confused_pairs"]:
        print(f"\nMost Confused Pairs:")
        for pair in metrics["most_confused_pairs"][:5]:
            print(f"  {pair['true_class']} -> {pair['predicted_class']}: {pair['count']}")

