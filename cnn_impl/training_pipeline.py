import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, 
    roc_auc_score, roc_curve, confusion_matrix,
    classification_report
)
from tqdm import tqdm
import os
import json
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import warnings

class MetricsTracker:
    """Track and store training metrics"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset all metrics"""
        self.train_losses = []
        self.train_accuracies = []
        self.train_f1_scores = []
        
        self.val_losses = []
        self.val_accuracies = []
        self.val_f1_scores = []
        self.val_auc_scores = []
        self.val_sensitivities = []
        self.val_specificities = []
        
        self.learning_rates = []
        self.epochs = []
        
        # For error analysis
        self.misclassified_samples = []
        
    def add_epoch(self, epoch: int, train_metrics: Dict, val_metrics: Dict, lr: float):
        """Add metrics for one epoch"""
        self.epochs.append(epoch)
        self.learning_rates.append(lr)
        
        # Training metrics
        self.train_losses.append(train_metrics['loss'])
        self.train_accuracies.append(train_metrics['accuracy'])
        self.train_f1_scores.append(train_metrics['f1'])
        
        # Validation metrics
        self.val_losses.append(val_metrics['loss'])
        self.val_accuracies.append(val_metrics['accuracy'])
        self.val_f1_scores.append(val_metrics['f1'])
        self.val_auc_scores.append(val_metrics['auc'])
        self.val_sensitivities.append(val_metrics['sensitivity'])
        self.val_specificities.append(val_metrics['specificity'])
    
    def get_best_epoch(self, metric='val_f1'):
        """Get epoch with best validation metric"""
        if metric == 'val_f1':
            return np.argmax(self.val_f1_scores)
        elif metric == 'val_auc':
            return np.argmax(self.val_auc_scores)
        elif metric == 'val_loss':
            return np.argmin(self.val_losses)
        else:
            raise ValueError(f"Unknown metric: {metric}")

class ModelCheckpointer:
    """Handle model checkpointing and saving"""
    
    def __init__(self, checkpoint_dir: str = 'models', save_best_only: bool = True):
        self.checkpoint_dir = checkpoint_dir
        self.save_best_only = save_best_only
        self.best_score = -np.inf
        self.best_epoch = -1
        
        # Create checkpoint directory
        os.makedirs(checkpoint_dir, exist_ok=True)
    
    def save_checkpoint(self, model: nn.Module, optimizer, scheduler, 
                       epoch: int, metrics: Dict, is_best: bool = False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'metrics': metrics,
            'timestamp': datetime.now().isoformat()
        }
        
        # Save current epoch
        if not self.save_best_only:
            torch.save(checkpoint, os.path.join(self.checkpoint_dir, f'checkpoint_epoch_{epoch}.pt'))
        
        # Save best model
        if is_best:
            torch.save(checkpoint, os.path.join(self.checkpoint_dir, 'best_model.pt'))
            self.best_score = metrics['f1']
            self.best_epoch = epoch
            print(f"💾 New best model saved! Epoch {epoch}, F1: {metrics['f1']:.4f}")
    
    def load_checkpoint(self, model: nn.Module, optimizer=None, scheduler=None, 
                       checkpoint_path: str = None):
        """Load model checkpoint"""
        if checkpoint_path is None:
            checkpoint_path = os.path.join(self.checkpoint_dir, 'best_model.pt')
        
        if not os.path.exists(checkpoint_path):
            print(f"⚠️ Checkpoint not found: {checkpoint_path}")
            return None
        
        checkpoint = torch.load(checkpoint_path, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        if optimizer:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if scheduler:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        print(f"✅ Loaded checkpoint from epoch {checkpoint['epoch']}")
        return checkpoint

def calculate_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict:
    """Calculate comprehensive binary classification metrics"""
    
    # Basic metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary')
    
    # Medical metrics (for pneumonia detection)
    # Sensitivity = Recall = True Positive Rate
    sensitivity = recall
    
    # Specificity = True Negative Rate
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    # AUC-ROC
    try:
        auc = roc_auc_score(y_true, y_prob)
    except ValueError:
        auc = 0.0  # If only one class present
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'sensitivity': sensitivity,  # Important for medical: ability to detect pneumonia
        'specificity': specificity,  # Important for medical: ability to correctly identify normal
        'auc': auc
    }

def train_epoch(model: nn.Module, dataloader: DataLoader, criterion, optimizer, device: str) -> Dict:
    """Train model for one epoch"""
    model.train()
    
    running_loss = 0.0
    all_predictions = []
    all_probabilities = []
    all_targets = []
    
    progress_bar = tqdm(dataloader, desc="Training", leave=False)
    
    for images, targets in progress_bar:
        images, targets = images.to(device), targets.to(device).float().unsqueeze(1)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, targets)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Track metrics
        running_loss += loss.item()
        probabilities = torch.sigmoid(outputs).cpu().detach().numpy()
        predictions = (probabilities > 0.5).astype(int)
        
        all_predictions.extend(predictions.flatten())
        all_probabilities.extend(probabilities.flatten())
        all_targets.extend(targets.cpu().numpy().flatten())
        
        # Update progress bar
        progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    # Calculate epoch metrics
    avg_loss = running_loss / len(dataloader)
    metrics = calculate_binary_metrics(
        np.array(all_targets), 
        np.array(all_predictions), 
        np.array(all_probabilities)
    )
    metrics['loss'] = avg_loss
    
    return metrics

def validate_epoch(model: nn.Module, dataloader: DataLoader, criterion, device: str, 
                  save_misclassified: bool = False) -> Tuple[Dict, List]:
    """Validate model for one epoch"""
    model.eval()
    
    running_loss = 0.0
    all_predictions = []
    all_probabilities = []
    all_targets = []
    misclassified_samples = []
    
    progress_bar = tqdm(dataloader, desc="Validation", leave=False)
    
    with torch.no_grad():
        for batch_idx, (images, targets) in enumerate(progress_bar):
            images, targets = images.to(device), targets.to(device).float().unsqueeze(1)
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, targets)
            
            # Track metrics
            running_loss += loss.item()
            probabilities = torch.sigmoid(outputs).cpu().numpy()
            predictions = (probabilities > 0.5).astype(int)
            
            all_predictions.extend(predictions.flatten())
            all_probabilities.extend(probabilities.flatten())
            all_targets.extend(targets.cpu().numpy().flatten())
            
            # Save misclassified samples for error analysis
            if save_misclassified:
                for i in range(len(predictions)):
                    if predictions[i] != targets[i].cpu().numpy():
                        misclassified_samples.append({
                            'image': images[i].cpu(),
                            'true_label': int(targets[i].cpu().numpy()),
                            'predicted_label': int(predictions[i]),
                            'probability': float(probabilities[i]),
                            'batch_idx': batch_idx,
                            'sample_idx': i
                        })
            
            # Update progress bar
            progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    # Calculate epoch metrics
    avg_loss = running_loss / len(dataloader)
    metrics = calculate_binary_metrics(
        np.array(all_targets), 
        np.array(all_predictions), 
        np.array(all_probabilities)
    )
    metrics['loss'] = avg_loss
    
    return metrics, misclassified_samples

def plot_learning_curves(tracker: MetricsTracker, save_path: str = None, show_plot: bool = True):
    """Plot comprehensive learning curves"""
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    epochs = tracker.epochs
    
    # Loss curves
    axes[0, 0].plot(epochs, tracker.train_losses, 'b-', label='Train Loss', linewidth=2)
    axes[0, 0].plot(epochs, tracker.val_losses, 'r-', label='Validation Loss', linewidth=2)
    axes[0, 0].set_title('Loss Curves', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Accuracy curves
    axes[0, 1].plot(epochs, tracker.train_accuracies, 'b-', label='Train Accuracy', linewidth=2)
    axes[0, 1].plot(epochs, tracker.val_accuracies, 'r-', label='Validation Accuracy', linewidth=2)
    axes[0, 1].set_title('Accuracy Curves', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # F1 Score curves
    axes[0, 2].plot(epochs, tracker.train_f1_scores, 'b-', label='Train F1', linewidth=2)
    axes[0, 2].plot(epochs, tracker.val_f1_scores, 'r-', label='Validation F1', linewidth=2)
    axes[0, 2].set_title('F1 Score Curves', fontsize=14, fontweight='bold')
    axes[0, 2].set_xlabel('Epoch')
    axes[0, 2].set_ylabel('F1 Score')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    # Medical metrics (Sensitivity & Specificity)
    axes[1, 0].plot(epochs, tracker.val_sensitivities, 'g-', label='Sensitivity (Recall)', linewidth=2)
    axes[1, 0].plot(epochs, tracker.val_specificities, 'orange', label='Specificity', linewidth=2)
    axes[1, 0].set_title('Medical Metrics', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Score')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # AUC curves
    axes[1, 1].plot(epochs, tracker.val_auc_scores, 'purple', label='Validation AUC', linewidth=2)
    axes[1, 1].set_title('AUC-ROC Curves', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('AUC Score')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # Learning rate
    axes[1, 2].plot(epochs, tracker.learning_rates, 'brown', label='Learning Rate', linewidth=2)
    axes[1, 2].set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
    axes[1, 2].set_xlabel('Epoch')
    axes[1, 2].set_ylabel('Learning Rate')
    axes[1, 2].set_yscale('log')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)
    
    # Add best epoch markers
    best_epoch = tracker.get_best_epoch('val_f1')
    for ax in axes.flat:
        if len(tracker.epochs) > 0:
            ax.axvline(x=tracker.epochs[best_epoch], color='red', linestyle='--', alpha=0.7, label='Best Epoch')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"📊 Learning curves saved to {save_path}")
    
    if show_plot:
        plt.show()
    else:
        plt.close()

def analyze_errors(misclassified_samples: List[Dict], class_names: List[str] = ['NORMAL', 'PNEUMONIA'], 
                  max_samples: int = 16, save_path: str = None):
    """Analyze and visualize misclassified samples"""
    
    if not misclassified_samples:
        print("No misclassified samples to analyze!")
        return
    
    # Limit number of samples to display
    samples_to_show = min(max_samples, len(misclassified_samples))
    samples = misclassified_samples[:samples_to_show]
    
    # Calculate grid size
    cols = 4
    rows = (samples_to_show + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(16, 4 * rows))
    if rows == 1:
        axes = axes.reshape(1, -1)
    
    for i, sample in enumerate(samples):
        row, col = i // cols, i % cols
        ax = axes[row, col]
        
        # Display image
        image = sample['image'].squeeze()  # Remove channel dimension
        # Fix: Transpose from (C, H, W) to (H, W, C) for matplotlib
        if image.shape[0] == 3:  # RGB image
            image = image.permute(1, 2, 0)
        ax.imshow(image, cmap='gray')
        
        # Create title with error information
        true_class = class_names[sample['true_label']]
        pred_class = class_names[sample['predicted_label']]
        confidence = sample['probability']
        
        # Color code: red for high confidence errors, orange for low confidence
        color = 'red' if confidence > 0.7 or confidence < 0.3 else 'orange'
        
        title = f"True: {true_class}\nPred: {pred_class}\nConf: {confidence:.3f}"
        ax.set_title(title, color=color, fontweight='bold')
        ax.axis('off')
    
    # Hide unused subplots
    for i in range(samples_to_show, rows * cols):
        row, col = i // cols, i % cols
        axes[row, col].axis('off')
    
    plt.suptitle(f'Error Analysis: {len(misclassified_samples)} Misclassified Samples', 
                fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"🔍 Error analysis saved to {save_path}")
    
    plt.show()
    
    # Print error statistics
    print("\n" + "="*50)
    print("ERROR ANALYSIS SUMMARY")
    print("="*50)
    
    # Count error types
    false_positives = sum(1 for s in misclassified_samples if s['predicted_label'] == 1 and s['true_label'] == 0)
    false_negatives = sum(1 for s in misclassified_samples if s['predicted_label'] == 0 and s['true_label'] == 1)
    
    print(f"Total misclassified: {len(misclassified_samples)}")
    print(f"False Positives (Normal → Pneumonia): {false_positives}")
    print(f"False Negatives (Pneumonia → Normal): {false_negatives}")
    
    # Confidence analysis
    high_confidence_errors = [s for s in misclassified_samples if s['probability'] > 0.7 or s['probability'] < 0.3]
    print(f"High confidence errors: {len(high_confidence_errors)} ({100*len(high_confidence_errors)/len(misclassified_samples):.1f}%)")
    
    return {
        'total_errors': len(misclassified_samples),
        'false_positives': false_positives,
        'false_negatives': false_negatives,
        'high_confidence_errors': len(high_confidence_errors)
    }

def create_confusion_matrix_plot(y_true: np.ndarray, y_pred: np.ndarray, 
                                class_names: List[str] = ['NORMAL', 'PNEUMONIA'],
                                save_path: str = None):
    """Create and plot confusion matrix"""
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count'})
    
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    
    # Add percentages
    total = np.sum(cm)
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            percentage = cm[i, j] / total * 100
            plt.text(j + 0.5, i + 0.7, f'({percentage:.1f}%)', 
                    ha='center', va='center', fontsize=10, color='gray')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"📊 Confusion matrix saved to {save_path}")
    
    plt.show()

def train_pneumonia_model(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader,
                         criterion, optimizer, scheduler, device: str,
                         num_epochs: int = 25, checkpoint_dir: str = 'models',
                         patience: int = 10, min_delta: float = 0.001,
                         save_learning_curves: bool = True, save_error_analysis: bool = True) -> Tuple[nn.Module, MetricsTracker]:
    """
    Complete training pipeline for pneumonia detection model
    
    Args:
        model: PyTorch model
        train_loader: Training data loader
        val_loader: Validation data loader
        criterion: Loss function
        optimizer: Optimizer
        scheduler: Learning rate scheduler
        device: Device to train on
        num_epochs: Maximum number of epochs
        checkpoint_dir: Directory to save checkpoints
        patience: Early stopping patience
        min_delta: Minimum improvement for early stopping
        save_learning_curves: Whether to save learning curve plots
        save_error_analysis: Whether to save error analysis plots
    
    Returns:
        Tuple of (trained_model, metrics_tracker)
    """
    
    print("🚀 Starting Pneumonia Detection Training")
    print("="*60)
    print(f"Device: {device}")
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    print(f"Batch size: {train_loader.batch_size}")
    print(f"Max epochs: {num_epochs}")
    print(f"Early stopping patience: {patience}")
    print("="*60)
    
    # Initialize trackers
    tracker = MetricsTracker()
    checkpointer = ModelCheckpointer(checkpoint_dir)
    
    # Early stopping variables
    best_val_f1 = -np.inf
    epochs_without_improvement = 0
    
    # Training loop
    for epoch in range(num_epochs):
        print(f"\n📅 Epoch {epoch+1}/{num_epochs}")
        print("-" * 40)
        
        # Train
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # Validate (save misclassified samples on last epoch or periodically)
        save_misclassified = save_error_analysis and (epoch == num_epochs - 1 or epoch % 5 == 0)
        val_metrics, misclassified = validate_epoch(model, val_loader, criterion, device, save_misclassified)
        
        # Update learning rate
        scheduler.step(val_metrics['loss'])
        current_lr = optimizer.param_groups[0]['lr']
        
        # Track metrics
        tracker.add_epoch(epoch, train_metrics, val_metrics, current_lr)
        if save_misclassified:
            tracker.misclassified_samples = misclassified
        
        # Print epoch results
        print(f"Train - Loss: {train_metrics['loss']:.4f}, Acc: {train_metrics['accuracy']:.4f}, F1: {train_metrics['f1']:.4f}")
        print(f"Val   - Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['accuracy']:.4f}, F1: {val_metrics['f1']:.4f}")
        print(f"Val   - AUC: {val_metrics['auc']:.4f}, Sens: {val_metrics['sensitivity']:.4f}, Spec: {val_metrics['specificity']:.4f}")
        print(f"LR: {current_lr:.2e}")
        
        # Check for improvement
        is_best = val_metrics['f1'] > best_val_f1 + min_delta
        if is_best:
            best_val_f1 = val_metrics['f1']
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        
        # Save checkpoint
        checkpointer.save_checkpoint(model, optimizer, scheduler, epoch, val_metrics, is_best)
        
        # Early stopping check
        if epochs_without_improvement >= patience:
            print(f"\n⏰ Early stopping triggered after {patience} epochs without improvement")
            print(f"Best validation F1: {best_val_f1:.4f}")
            break
    
    # Final results
    print("\n" + "="*60)
    print("🎯 TRAINING COMPLETED")
    print("="*60)
    
    best_epoch = tracker.get_best_epoch('val_f1')
    print(f"Best epoch: {best_epoch + 1}")
    print(f"Best validation metrics:")
    print(f"  - F1 Score: {tracker.val_f1_scores[best_epoch]:.4f}")
    print(f"  - Accuracy: {tracker.val_accuracies[best_epoch]:.4f}")
    print(f"  - AUC-ROC: {tracker.val_auc_scores[best_epoch]:.4f}")
    print(f"  - Sensitivity: {tracker.val_sensitivities[best_epoch]:.4f}")
    print(f"  - Specificity: {tracker.val_specificities[best_epoch]:.4f}")
    
    # Save learning curves
    if save_learning_curves:
        curves_path = os.path.join(checkpoint_dir, 'learning_curves.png')
        plot_learning_curves(tracker, curves_path, show_plot=True)
    
    # Load best model
    best_checkpoint = checkpointer.load_checkpoint(model, optimizer, scheduler)
    
    # Error analysis
    if save_error_analysis and tracker.misclassified_samples:
        error_path = os.path.join(checkpoint_dir, 'error_analysis.png')
        error_stats = analyze_errors(tracker.misclassified_samples, save_path=error_path)
        
        # Save error statistics
        with open(os.path.join(checkpoint_dir, 'error_statistics.json'), 'w') as f:
            json.dump(error_stats, f, indent=2)
    
    # Save final metrics (convert numpy types to native Python types)
    final_metrics = {
        'best_epoch': convert_to_json_serializable(best_epoch + 1),
        'best_val_f1': convert_to_json_serializable(tracker.val_f1_scores[best_epoch]),
        'best_val_accuracy': convert_to_json_serializable(tracker.val_accuracies[best_epoch]),
        'best_val_auc': convert_to_json_serializable(tracker.val_auc_scores[best_epoch]),
        'best_val_sensitivity': convert_to_json_serializable(tracker.val_sensitivities[best_epoch]),
        'best_val_specificity': convert_to_json_serializable(tracker.val_specificities[best_epoch]),
        'total_epochs_trained': convert_to_json_serializable(len(tracker.epochs)),
        'training_time': datetime.now().isoformat()
    }
    
    with open(os.path.join(checkpoint_dir, 'final_metrics.json'), 'w') as f:
        json.dump(final_metrics, f, indent=2)
    
    print(f"\n📁 All results saved to: {checkpoint_dir}")
    print("✅ Training pipeline completed successfully!")
    
    return model, tracker

def evaluate_on_test_set(model: nn.Module, test_loader: DataLoader, criterion, device: str,
                        class_names: List[str] = ['NORMAL', 'PNEUMONIA'],
                        save_dir: str = 'models') -> Dict:
    """
    Comprehensive evaluation on test set
    
    Args:
        model: Trained model
        test_loader: Test data loader
        criterion: Loss function
        device: Device for evaluation
        class_names: Class names for plotting
        save_dir: Directory to save results
    
    Returns:
        Dictionary with comprehensive test metrics
    """
    
    print("\n🧪 EVALUATING ON TEST SET")
    print("="*50)
    
    model.eval()
    test_metrics, misclassified = validate_epoch(model, test_loader, criterion, device, save_misclassified=True)
    
    # Print comprehensive results
    print("📊 Test Set Results:")
    print("-" * 30)
    print(f"Loss: {test_metrics['loss']:.4f}")
    print(f"Accuracy: {test_metrics['accuracy']:.4f} ({test_metrics['accuracy']*100:.2f}%)")
    print(f"Precision: {test_metrics['precision']:.4f}")
    print(f"Recall (Sensitivity): {test_metrics['recall']:.4f}")
    print(f"F1 Score: {test_metrics['f1']:.4f}")
    print(f"Specificity: {test_metrics['specificity']:.4f}")
    print(f"AUC-ROC: {test_metrics['auc']:.4f}")
    
    # Create test results visualizations
    if save_dir:
        # Get all predictions for confusion matrix
        all_targets = []
        all_predictions = []
        all_probabilities = []
        
        model.eval()
        with torch.no_grad():
            for images, targets in test_loader:
                images, targets = images.to(device), targets.to(device).float()
                outputs = model(images)
                probabilities = torch.sigmoid(outputs).cpu().numpy()
                predictions = (probabilities > 0.5).astype(int)
                
                all_targets.extend(targets.cpu().numpy())
                all_predictions.extend(predictions.flatten())
                all_probabilities.extend(probabilities.flatten())
        
        # Confusion matrix
        cm_path = os.path.join(save_dir, 'test_confusion_matrix.png')
        create_confusion_matrix_plot(np.array(all_targets), np.array(all_predictions), 
                                   class_names, cm_path)
        
        # ROC curve
        plt.figure(figsize=(8, 6))
        fpr, tpr, _ = roc_curve(all_targets, all_probabilities)
        plt.plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC Curve (AUC = {test_metrics["auc"]:.3f})')
        plt.plot([0, 1], [0, 1], 'r--', label='Random Classifier')
        plt.xlabel('False Positive Rate (1 - Specificity)')
        plt.ylabel('True Positive Rate (Sensitivity)')
        plt.title('ROC Curve - Test Set')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        roc_path = os.path.join(save_dir, 'test_roc_curve.png')
        plt.savefig(roc_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        # Error analysis on test set
        if misclassified:
            error_path = os.path.join(save_dir, 'test_error_analysis.png')
            analyze_errors(misclassified, class_names, save_path=error_path)
        
        # Save detailed classification report
        report = classification_report(all_targets, all_predictions, 
                                     target_names=class_names, output_dict=True)
        report_path = os.path.join(save_dir, 'test_classification_report.json')
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"\n📁 Test results saved to: {save_dir}")
    
    return test_metrics

def convert_to_json_serializable(obj):
    """Convert numpy types to JSON serializable types"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj
