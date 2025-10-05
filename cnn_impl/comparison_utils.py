import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
import os
import json
import pandas as pd
from datetime import timedelta

# Import from training pipeline
from training_pipeline import validate_epoch, calculate_binary_metrics, evaluate_on_test_set


def compare_models_validation_curves(models_dict: Dict, val_loader, device: str,
                                    criterions_dict: Optional[Dict] = None,
                                    training_times: Optional[Dict] = None,
                                    save_path: str = None, show_plot: bool = True) -> Dict:
    """
    Compare multiple models on validation set and plot metric curves
    
    Args:
        models_dict: Dictionary with {model_name: model} pairs
        val_loader: Validation data loader
        device: Device for evaluation
        criterions_dict: Optional dict with {model_name: criterion} pairs. If None, uses BCEWithLogitsLoss
        training_times: Optional dict with {model_name: training_time_seconds} pairs
        save_path: Path to save the plot (optional)
        show_plot: Whether to display the plot
    
    Returns:
        Dictionary with results for each model
    """
    
    print(f"🔍 Comparing {len(models_dict)} models on validation set...")
    
    results = {}
    colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown', 'pink', 'gray']
    
    # Default criterion if not provided
    default_criterion = nn.BCEWithLogitsLoss()
    
    # Evaluate each model
    for i, (model_name, model) in enumerate(models_dict.items()):
        print(f"Evaluating {model_name}...")
        
        # Get criterion for this model
        if criterions_dict and model_name in criterions_dict:
            criterion = criterions_dict[model_name]
        else:
            criterion = default_criterion
        
        model = model.to(device)
        model.eval()
        
        # Use validate_epoch from training_pipeline
        metrics, _ = validate_epoch(model, val_loader, criterion, device, save_misclassified=False)
        
        results[model_name] = {
            'metrics': metrics,
            'color': colors[i % len(colors)]
        }
        
        # Add training time if provided
        if training_times and model_name in training_times:
            results[model_name]['training_time'] = training_times[model_name]
        
        print(f"  Acc: {metrics['accuracy']:.3f}, F1: {metrics['f1']:.3f}, AUC: {metrics['auc']:.3f}")
        if training_times and model_name in training_times:
            formatted_time = str(timedelta(seconds=int(training_times[model_name])))
            print(f"  Training Time: {formatted_time}")
    
    # Determine subplot layout based on whether we have training times
    if len(models_dict) >= 3:
        if training_times:
            fig, axes = plt.subplots(3, 3, figsize=(20, 16))  # Larger figure
        else:
            fig, axes = plt.subplots(2, 3, figsize=(18, 12))   # Larger figure
    else:
        # Original size for 2 models
        if training_times:
            fig, axes = plt.subplots(3, 3, figsize=(18, 15))
        else:
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    axes = axes.flatten()
    metrics_to_plot = [
        ('accuracy', 'Accuracy'),
        ('f1', 'F1 Score'), 
        ('auc', 'AUC-ROC'),
        ('sensitivity', 'Sensitivity (Recall)'),
        ('specificity', 'Specificity'),
        ('loss', 'Loss'),
        ('training_time', 'Training Time (seconds)')
    ]
    
    for i, (metric_key, metric_name) in enumerate(metrics_to_plot):
        ax = axes[i]
        
        model_names = list(results.keys())
        
        # Handle training time separately
        if metric_key == 'training_time':
            if training_times:
                values = [training_times.get(name, 0) for name in model_names]
                # Convert to minutes for better readability if > 60 seconds
                if max(values) > 60:
                    values = [v/60 for v in values]
                    metric_name = 'Training Time (minutes)'
            else:
                continue
        else:
            values = [results[name]['metrics'][metric_key] for name in model_names]
        
        colors_list = [results[name]['color'] for name in model_names]
        
        bars = ax.bar(model_names, values, color=colors_list, alpha=0.7, edgecolor='black', linewidth=1.5)
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            if metric_key == 'training_time':
                if 'minutes' in metric_name:
                    label = f'{value:.1f}m'
                else:
                    label = f'{value:.0f}s'
            else:
                label = f'{value:.3f}'
            
            ax.text(bar.get_x() + bar.get_width()/2., height + (max(values) * 0.01),
                   label, ha='center', va='bottom', fontweight='bold', fontsize=10)
        
        ax.set_title(f'{metric_name}', fontsize=14, fontweight='bold')
        ax.set_ylabel(metric_name.split('(')[0].strip(), fontsize=12)
        ax.grid(True, alpha=0.3, axis='y')
        
        # Rotate labels if model names are long
        if any(len(name) > 10 for name in model_names):
            ax.tick_params(axis='x', rotation=45)
        
        # Set y-axis limits
        if metric_key == 'loss' or metric_key == 'training_time':
            # For loss and training time, start from 0 and add margin
            max_val = max(values)
            ax.set_ylim(0, max_val * 1.1)
        else:
            # For other metrics (0-1 scale)
            ax.set_ylim(0, 1.05)
    
    # Hide unused subplots
    for i in range(len(metrics_to_plot), len(axes)):
        axes[i].axis('off')
    
    plt.suptitle('Model Performance Comparison on Validation Set', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"📊 Comparison plot saved to: {save_path}")
    
    if show_plot:
        plt.show()
    else:
        plt.close()
    
    # Print detailed summary
    print("\n" + "="*60)
    print("📊 DETAILED COMPARISON SUMMARY")
    print("="*60)
    
    # Find best model for each metric
    best_models = {}
    for metric_key, metric_name in metrics_to_plot:
        if metric_key == 'training_time':
            continue  # Skip training time for "best" comparison
        if metric_key == 'loss':
            best_model = min(results.keys(), key=lambda k: results[k]['metrics'][metric_key])
        else:
            best_model = max(results.keys(), key=lambda k: results[k]['metrics'][metric_key])
        best_models[metric_key] = best_model
    
    # Print results for each model
    for model_name, result in results.items():
        print(f"\n🤖 {model_name}:")
        m = result['metrics']
        for metric_key, metric_name in metrics_to_plot:
            if metric_key == 'training_time':
                if training_times and model_name in training_times:
                    time_str = str(timedelta(seconds=int(training_times[model_name])))
                    print(f"   Training Time: {time_str}")
                continue
                
            value = m[metric_key]
            is_best = best_models.get(metric_key) == model_name
            marker = "🏆" if is_best else "  "
            print(f"{marker} {metric_name}: {value:.4f}")
    
    # Training time comparison
    if training_times and len(training_times) > 1:
        print(f"\n⏱️  TRAINING TIME ANALYSIS:")
        fastest_model = min(training_times.keys(), key=lambda k: training_times[k])
        slowest_model = max(training_times.keys(), key=lambda k: training_times[k])
        time_diff = training_times[slowest_model] - training_times[fastest_model]
        percentage_diff = (time_diff / training_times[fastest_model]) * 100
        
        print(f"🚀 Fastest: {fastest_model} ({str(timedelta(seconds=int(training_times[fastest_model])))})")
        print(f"🐌 Slowest: {slowest_model} ({str(timedelta(seconds=int(training_times[slowest_model])))})")
        print(f"📈 Time difference: {str(timedelta(seconds=int(time_diff)))} ({percentage_diff:.1f}% slower)")
    
    # Overall best model (by F1 score)
    overall_best = max(results.keys(), key=lambda k: results[k]['metrics']['f1'])
    print(f"\n🏆 Overall Best Model (by F1 Score): {overall_best}")
    
    return results


def compare_training_histories(models_metrics_dict: Dict, save_path: str = None, show_plot: bool = True):
    """
    Compare training histories from multiple models' metrics trackers
    
    Args:
        models_metrics_dict: Dictionary with {model_name: metrics_tracker} pairs
        save_path: Path to save the plot (optional)
        show_plot: Whether to display the plot
    """
    
    print(f"📈 Comparing training histories for {len(models_metrics_dict)} models...")
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown']
    
    # Metrics to plot
    metrics_info = [
        ('val_losses', 'Validation Loss'),
        ('val_accuracies', 'Validation Accuracy'),
        ('val_f1_scores', 'Validation F1 Score'),
        ('val_auc_scores', 'Validation AUC-ROC'),
        ('val_sensitivities', 'Validation Sensitivity'),
        ('val_specificities', 'Validation Specificity')
    ]
    
    for i, (metric_attr, metric_name) in enumerate(metrics_info):
        ax = axes[i]
        
        for j, (model_name, metrics_tracker) in enumerate(models_metrics_dict.items()):
            color = colors[j % len(colors)]
            epochs = metrics_tracker.epochs
            values = getattr(metrics_tracker, metric_attr)
            
            ax.plot(epochs, values, color=color, linewidth=2, marker='o', 
                   markersize=4, label=model_name, alpha=0.8)
            
            # Mark best epoch
            if metric_attr == 'val_losses':
                best_idx = np.argmin(values)
            else:
                best_idx = np.argmax(values)
            
            ax.scatter(epochs[best_idx], values[best_idx], color=color, 
                      s=100, marker='*', edgecolors='black', linewidth=1, zorder=10)
        
        ax.set_title(metric_name, fontsize=14, fontweight='bold')
        ax.set_xlabel('Epoch')
        ax.set_ylabel(metric_name.split()[-1])  # Just the metric name without "Validation"
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Set y-axis limits
        if 'loss' in metric_attr.lower():
            ax.set_ylim(bottom=0)
        else:
            ax.set_ylim(0, 1.05)
    
    plt.suptitle('Training History Comparison', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"📊 Training history comparison saved to: {save_path}")
    
    if show_plot:
        plt.show()
    else:
        plt.close()
    
    # Print summary of best epochs
    print("\n" + "="*50)
    print("📊 TRAINING HISTORY SUMMARY")
    print("="*50)
    
    for model_name, metrics_tracker in models_metrics_dict.items():
        best_epoch_f1 = metrics_tracker.get_best_epoch('val_f1')
        best_f1 = metrics_tracker.val_f1_scores[best_epoch_f1]
        best_acc = metrics_tracker.val_accuracies[best_epoch_f1]
        best_auc = metrics_tracker.val_auc_scores[best_epoch_f1]
        
        print(f"\n🤖 {model_name}:")
        print(f"  Best Epoch: {best_epoch_f1 + 1}")
        print(f"  Best F1: {best_f1:.4f}")
        print(f"  Best Accuracy: {best_acc:.4f}")
        print(f"  Best AUC: {best_auc:.4f}")
        print(f"  Total Epochs Trained: {len(metrics_tracker.epochs)}")


def create_test_comparison_plot(test_results: Dict, training_times: Optional[Dict] = None,
                               save_path: str = None, show_plot: bool = True):
    """Create comparison plot specifically for test set results"""
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown']
    
    metrics_to_plot = [
        ('accuracy', 'Test Accuracy'),
        ('f1', 'Test F1 Score'), 
        ('auc', 'Test AUC-ROC'),
        ('sensitivity', 'Test Sensitivity'),
        ('specificity', 'Test Specificity'),
        ('loss', 'Test Loss')
    ]
    
    for i, (metric_key, metric_name) in enumerate(metrics_to_plot):
        ax = axes[i]
        
        model_names = list(test_results.keys())
        values = [test_results[name][metric_key] for name in model_names]
        colors_list = [colors[j % len(colors)] for j in range(len(model_names))]
        
        bars = ax.bar(model_names, values, color=colors_list, alpha=0.8, 
                     edgecolor='black', linewidth=2)
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + (max(values) * 0.01),
                   f'{value:.3f}', ha='center', va='bottom', 
                   fontweight='bold', fontsize=11)
        
        ax.set_title(f'{metric_name}', fontsize=14, fontweight='bold')
        ax.set_ylabel(metric_name.split()[-1], fontsize=12)
        ax.grid(True, alpha=0.3, axis='y')
        
        # Rotate labels if needed
        if any(len(name) > 10 for name in model_names):
            ax.tick_params(axis='x', rotation=45)
        
        # Set y-axis limits
        if metric_key == 'loss':
            max_val = max(values)
            ax.set_ylim(0, max_val * 1.1)
        else:
            ax.set_ylim(0, 1.05)
    
    plt.suptitle('🧪 Final Test Set Performance Comparison', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"📊 Test comparison plot saved to: {save_path}")
    
    if show_plot:
        plt.show()
    else:
        plt.close()


def model_comparison(trained_models: Dict, metrics_trackers: Dict, 
                    val_loader, test_loader, device: str, 
                    criterions_dict: Optional[Dict] = None,
                    training_times: Optional[Dict] = None,
                    save_dir: str = 'comparison_results'):
    """
    Comprehensive comparison combining validation performance, test performance, and training history
    
    Args:
        trained_models: Dictionary with {model_name: trained_model} pairs
        metrics_trackers: Dictionary with {model_name: metrics_tracker} pairs  
        val_loader: Validation data loader
        test_loader: Test data loader
        device: Device for evaluation
        criterions_dict: Optional dict with {model_name: criterion} pairs
        training_times: Optional dict with {model_name: training_time_seconds} pairs
        save_dir: Directory to save all comparison results
    """
    
    print("🔬 COMPREHENSIVE MODEL COMPARISON")
    print("="*60)
    
    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    
    # 1. Compare current validation performance
    print("\n1️⃣ Comparing validation performance...")
    validation_results = compare_models_validation_curves(
        models_dict=trained_models,
        val_loader=val_loader,
        device=device,
        criterions_dict=criterions_dict,
        training_times=training_times,
        save_path=os.path.join(save_dir, 'validation_comparison.png'),
        show_plot=True
    )
    
    # 2. Compare test set performance (FINAL EVALUATION)
    print("\n2️⃣ Evaluating models on test set...")
    test_results = {}
    
    # Default criterion if not provided
    default_criterion = nn.BCEWithLogitsLoss()
    
    for model_name, model in trained_models.items():
        print(f"\n🧪 Testing {model_name} on test set...")
        
        # Get criterion for this model
        if criterions_dict and model_name in criterions_dict:
            criterion = criterions_dict[model_name]
        else:
            criterion = default_criterion
        
        # CREATE THE SUBDIRECTORY FOR THIS MODEL'S TEST RESULTS
        model_test_dir = os.path.join(save_dir, f'{model_name}_test_results')
        os.makedirs(model_test_dir, exist_ok=True)
        
        # Evaluate on test set using the comprehensive function
        test_metrics = evaluate_on_test_set(
            model=model,
            test_loader=test_loader,
            criterion=criterion,
            device=device,
            class_names=['NORMAL', 'PNEUMONIA'],
            save_dir=model_test_dir  # Use the created directory
        )
        
        test_results[model_name] = test_metrics
        
        print(f"✅ {model_name} Test Results:")
        print(f"   Accuracy: {test_metrics['accuracy']:.4f}")
        print(f"   F1 Score: {test_metrics['f1']:.4f}")
        print(f"   AUC-ROC: {test_metrics['auc']:.4f}")
        print(f"   Sensitivity: {test_metrics['sensitivity']:.4f}")
        print(f"   Specificity: {test_metrics['specificity']:.4f}")
    
    # 3. Create test set comparison visualization
    print("\n3️⃣ Creating test set comparison...")
    create_test_comparison_plot(test_results, training_times, 
                               save_path=os.path.join(save_dir, 'test_set_comparison.png'))
    
    # 4. Compare training histories
    print("\n4️⃣ Comparing training histories...")
    compare_training_histories(
        metrics_trackers,
        save_path=os.path.join(save_dir, 'training_history_comparison.png'),
        show_plot=True
    )
    
    # 5. Save comprehensive comparison results
    comparison_summary = {
        'validation_results': {},
        'test_results': test_results,
        'training_summary': {},
        'training_times': training_times or {},
        'comparison_timestamp': str(pd.Timestamp.now())
    }
    
    # Validation results
    for model_name, result in validation_results.items():
        comparison_summary['validation_results'][model_name] = result['metrics']
    
    # Training summary
    for model_name, tracker in metrics_trackers.items():
        best_epoch = tracker.get_best_epoch('val_f1')
        summary = {
            'best_epoch': int(best_epoch + 1),
            'total_epochs': len(tracker.epochs),
            'best_val_f1': float(tracker.val_f1_scores[best_epoch]),
            'best_val_accuracy': float(tracker.val_accuracies[best_epoch]),
            'best_val_auc': float(tracker.val_auc_scores[best_epoch]),
            'final_train_loss': float(tracker.train_losses[-1]),
            'final_val_loss': float(tracker.val_losses[-1])
        }
        
        # Add training time and test results
        if training_times and model_name in training_times:
            summary['training_time_seconds'] = training_times[model_name]
            summary['training_time_formatted'] = str(timedelta(seconds=int(training_times[model_name])))
        
        if model_name in test_results:
            summary['test_accuracy'] = float(test_results[model_name]['accuracy'])
            summary['test_f1'] = float(test_results[model_name]['f1'])
            summary['test_auc'] = float(test_results[model_name]['auc'])
        
        comparison_summary['training_summary'][model_name] = summary
    
    # Save summary
    summary_path = os.path.join(save_dir, 'comparison_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(comparison_summary, f, indent=2)
    
    # 6. Print final comparison summary
    print("\n" + "="*60)
    print("🏆 FINAL MODEL COMPARISON SUMMARY")
    print("="*60)
    
    print("\n📊 VALIDATION vs TEST PERFORMANCE:")
    print("-" * 50)
    for model_name in trained_models.keys():
        val_f1 = validation_results[model_name]['metrics']['f1']
        test_f1 = test_results[model_name]['f1']
        val_acc = validation_results[model_name]['metrics']['accuracy']
        test_acc = test_results[model_name]['accuracy']
        
        print(f"\n🤖 {model_name}:")
        print(f"   Validation: F1={val_f1:.4f}, Acc={val_acc:.4f}")
        print(f"   Test:       F1={test_f1:.4f}, Acc={test_acc:.4f}")
        print(f"   Difference: F1={test_f1-val_f1:+.4f}, Acc={test_acc-val_acc:+.4f}")
    
    # Best model on test set
    best_test_model = max(test_results.keys(), key=lambda k: test_results[k]['f1'])
    print(f"\n🏆 BEST MODEL ON TEST SET: {best_test_model}")
    print(f"   Test F1: {test_results[best_test_model]['f1']:.4f}")
    print(f"   Test Accuracy: {test_results[best_test_model]['accuracy']:.4f}")
    print(f"   Test AUC: {test_results[best_test_model]['auc']:.4f}")
    
    if training_times:
        training_time = training_times[best_test_model]
        print(f"   Training Time: {str(timedelta(seconds=int(training_time)))}")
    
    print(f"\n📁 All results saved to: {save_dir}")
    print("✅ Comprehensive comparison completed!")
    
    return comparison_summary