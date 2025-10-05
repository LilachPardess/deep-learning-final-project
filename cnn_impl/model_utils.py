import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

class PneumoniaCNN(nn.Module):
    """
    CNN for Pneumonia Detection from Chest X-rays
    
    Architecture:
    - Feature Extraction Base: 3 convolutional blocks
    - Classification Head: Fully connected layers with dropout
    """
    
    def __init__(self, num_classes=1, adaptive_pool_size=(4, 4)):
        super(PneumoniaCNN, self).__init__()
        
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=16, kernel_size=5, padding=2),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
  
        self.block2 = nn.Sequential(
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.block3 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
    
        # Adaptive Pooling - Makes model input-size agnostic
        self.adaptive_pool = nn.AdaptiveAvgPool2d(adaptive_pool_size)
        
        # Calculate flatten size dynamically based on adaptive pool output
        # 64 channels * adaptive_pool_size[0] * adaptive_pool_size[1]
        self.flatten_size = 64 * adaptive_pool_size[0] * adaptive_pool_size[1]
        
        # Classification Head
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.flatten_size, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize model weights using Xavier/He initialization"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """Forward pass through the network"""
        # Feature extraction
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        
        x = self.adaptive_pool(x)

        # Classification
        x = self.classifier(x)
        
        return x
    
    def get_feature_maps(self, x):
        """
        Extract feature maps from each block for visualization
        Returns: Dictionary with feature maps from each block
        """
        features = {}
        
        # Block 1
        x = self.block1(x)
        features['block1'] = x.clone()
        
        # Block 2
        x = self.block2(x)
        features['block2'] = x.clone()
        
        # Block 3
        x = self.block3(x)
        features['block3'] = x.clone()
        
        return features

def create_model(device='cpu'):
    """
    Create and initialize the pneumonia detection model
    
    Args:
        device: torch device to move the model to
        
    Returns:
        model: Initialized PneumoniaCNN model
    """
    model = PneumoniaCNN(num_classes=1)
    model = model.to(device)
    
    return model

def count_parameters(model):
    """Count trainable parameters in the model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def print_model_summary(model, input_size=(1, 1, 224, 224)):
    """
    Print model architecture summary
    
    Args:
        model: PyTorch model
        input_size: Input tensor size (batch_size, channels, height, width)
    """
    print("Model Architecture Summary:")
    print("=" * 50)
    
    total_params = count_parameters(model)
    print(f"Total trainable parameters: {total_params:,}")
    print()
    
    # Print layer details
    print("Layer Details:")
    print("-" * 50)
    for name, module in model.named_modules():
        if len(list(module.children())) == 0:  # Only leaf modules
            params = sum(p.numel() for p in module.parameters())
            print(f"{name:<30} {str(module):<40} {params:>10,} params")

def visualize_feature_maps(model, dataloader, device='cpu', num_samples=1):
    """
    Visualize feature maps from different blocks of the CNN
    
    Args:
        model: Trained model
        dataloader: DataLoader with samples
        device: torch device
        num_samples: Number of samples to visualize
    """
    model.eval()
    
    with torch.no_grad():
        for i, (images, labels) in enumerate(dataloader):
            if i >= num_samples:
                break
                
            images = images.to(device)
            
            # Get feature maps
            features = model.get_feature_maps(images)
            
            # Plot original image and feature maps
            fig, axes = plt.subplots(2, 4, figsize=(16, 8))
            
            # Original image
            original_img = images[0, 0].cpu()
            axes[0, 0].imshow(original_img, cmap='gray')
            axes[0, 0].set_title('Original Image')
            axes[0, 0].axis('off')
            
            # Feature maps from each block (show first 6 channels)
            block_names = ['block1', 'block2', 'block3']
            for block_idx, block_name in enumerate(block_names):
                feature_map = features[block_name][0]  # First image in batch
                
                # Show first 2 channels for each block
                for channel_idx in range(min(2, feature_map.shape[0])):
                    row = channel_idx
                    col = block_idx + 1
                    
                    axes[row, col].imshow(feature_map[channel_idx].cpu(), cmap='viridis')
                    axes[row, col].set_title(f'{block_name.capitalize()} - Ch {channel_idx}')
                    axes[row, col].axis('off')
            
            # Hide unused subplots
            for row in range(2):
                for col in range(len(block_names) + 1, 4):
                    axes[row, col].axis('off')
            
            plt.tight_layout()
            plt.show()

def test_model_architecture():
    """Test the model architecture with a dummy input"""
    print("Testing CNN Architecture...")
    print("=" * 40)
    
    # Create model
    model = create_model()
    
    # Create dummy input (batch_size=2, channels=1, height=224, width=224)
    dummy_input = torch.randn(2, 1, 224, 224)
    
    # Forward pass
    with torch.no_grad():
        output = model(dummy_input)
    
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output range: [{output.min():.4f}, {output.max():.4f}]")
    
    # Print model summary
    print_model_summary(model)
    
    print("\n✅ Model architecture test passed!")
    
    return model

if __name__ == "__main__":
    test_model_architecture()