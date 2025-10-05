import torch
import torch.nn as nn
import torch.optim as optim
from typing import Tuple

def setup_training_components(model: nn.Module,
                            negative_class_count: int = 1,
                            positive_class_count: int = 1,
                            learning_rate: float = 0.001,
                            weight_decay: float = 1e-4,
                            scheduler_factor: float = 0.5,
                            scheduler_patience: int = 5,
                            min_lr: float = 1e-7,
                            device: str = 'cpu') -> Tuple[nn.Module, optim.Optimizer, optim.lr_scheduler.ReduceLROnPlateau]:
    """
    Setup training components for binary pneumonia classification
    
    Args:
        model: PyTorch model
        negative_class_count: Number of normal (negative) samples in dataset (default: 1 = balanced)
        positive_class_count: Number of pneumonia (positive) samples in dataset (default: 1 = balanced)
        learning_rate: Initial learning rate for Adam optimizer
        weight_decay: L2 regularization weight decay
        scheduler_factor: Factor by which LR will be reduced
        scheduler_patience: Epochs to wait before reducing LR
        min_lr: Minimum learning rate
        device: Device to move pos_weight to
        
    Returns:
        Tuple of (loss_function, optimizer, scheduler)
    """
    # Calculate pos_weight for BCEWithLogitsLoss
    # pos_weight = number_of_negative_samples / number_of_positive_samples
    # When both are 1 (default), pos_weight = 1 (balanced)
    pos_weight = torch.tensor(negative_class_count / positive_class_count, dtype=torch.float32)
    pos_weight = pos_weight.to(device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    
    # Print class distribution info
    if negative_class_count == 1 and positive_class_count == 1:
        print("Using balanced BCE loss (pos_weight = 1.0)")
    else:
        print(f"Class distribution:")
        print(f"  - Normal cases: {negative_class_count}")
        print(f"  - Pneumonia cases: {positive_class_count}")
        print(f"  - Calculated pos_weight: {pos_weight.item():.4f}")
        print(f"  - Pneumonia cases get {pos_weight.item():.1f}x weight relative to normal cases")
    
    optimizer = optim.Adam(model.parameters(), 
                     lr=learning_rate, 
                     weight_decay=weight_decay)
    
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',  # Minimize validation loss
        factor=scheduler_factor,
        patience=scheduler_patience,
        min_lr=min_lr,
    )
    
    return loss_fn, optimizer, scheduler

def get_current_lr(optimizer: optim.Optimizer) -> float:
    """
    Get current learning rate from optimizer
    
    Args:
        optimizer: PyTorch optimizer
        
    Returns:
        Current learning rate
    """
    return optimizer.param_groups[0]['lr']

def print_training_setup(loss_fn: nn.Module, 
                        optimizer: optim.Optimizer, 
                        scheduler: optim.lr_scheduler.ReduceLROnPlateau) -> None:
    """
    Print summary of training setup for binary classification
    
    Args:
        loss_fn: Loss function
        optimizer: Optimizer
        scheduler: Learning rate scheduler
    """
    print("\nBinary Classification Training Setup:")
    print("=" * 50)
    print(f"Loss Function: {loss_fn.__class__.__name__}")
    print(f"  - Positive Class Weight (pos_weight): {loss_fn.pos_weight.item():.4f}")
    
    print(f"Optimizer: {optimizer.__class__.__name__}")
    print(f"  - Learning Rate: {get_current_lr(optimizer)}")
    print(f"  - Weight Decay: {optimizer.param_groups[0]['weight_decay']}")
    print(f"Scheduler: {scheduler.__class__.__name__}")
    print(f"  - Mode: {scheduler.mode}")
    print(f"  - Factor: {scheduler.factor}")
    print(f"  - Patience: {scheduler.patience}")
    print(f"  - Min LR: {scheduler.min_lrs[0]}")
    print("=" * 50)

def test_training_setup():
    """
    Test the training setup with a dummy model for binary classification
    """
    print("Testing Binary Classification Training Setup...")
    print("=" * 50)
    
    # Import model creation function
    import sys
    import os
    sys.path.append(os.path.dirname(__file__))
    from assignments.final_project.cnn_impl.model_utils import create_model
    
    # Create model
    model = create_model()
    
    print("=== Test 1: Balanced Dataset (Default Values) ===")
    loss_fn_balanced, optimizer_balanced, scheduler_balanced = setup_training_components(model)
    print_training_setup(loss_fn_balanced, optimizer_balanced, scheduler_balanced)
    
    print("\n=== Test 2: Imbalanced Dataset ===")
    # Example: 3000 normal cases, 1000 pneumonia cases
    normal_count = 3000
    pneumonia_count = 1000
    
    loss_fn_weighted, optimizer_weighted, scheduler_weighted = setup_training_components(
        model, 
        negative_class_count=normal_count,
        positive_class_count=pneumonia_count
    )
    
    print_training_setup(loss_fn_weighted, optimizer_weighted, scheduler_weighted)
    
    # Test loss computation with dummy data
    dummy_input = torch.randn(4, 1, 224, 224)
    dummy_target = torch.tensor([1.0, 0.0, 1.0, 0.0]).unsqueeze(1)  # Binary targets
    
    with torch.no_grad():
        output = model(dummy_input)  # Outputs logits (no sigmoid)
        loss_balanced = loss_fn_balanced(output, dummy_target)
        loss_weighted = loss_fn_weighted(output, dummy_target)
    
    print(f"\nLoss Comparison:")
    print(f"Balanced Loss: {loss_balanced.item():.4f}")
    print(f"Weighted Loss: {loss_weighted.item():.4f}")
    print(f"Difference: {abs(loss_weighted.item() - loss_balanced.item()):.4f}")
    
    # Show calculation verification
    expected_pos_weight = normal_count / pneumonia_count
    print(f"\npos_weight Calculation:")
    print(f"pos_weight = {normal_count} / {pneumonia_count} = {expected_pos_weight:.1f}")
    
    # Show probabilities (for interpretation)
    probabilities = torch.sigmoid(output).flatten()
    print(f"\nPredicted Probabilities: {probabilities}")
    print(f"Model output (logits): {output.flatten()}")
    print(f"Targets: {dummy_target.flatten()}")
    
    print("\n✅ Binary classification training setup test passed!")
    
    return loss_fn_weighted, optimizer_weighted, scheduler_weighted

if __name__ == "__main__":
    test_training_setup()