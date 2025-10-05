import kagglehub
import os
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import torch
from torch.utils.data import DataLoader, ConcatDataset, Subset
from torchvision import datasets, transforms
import torch.nn as nn
from collections import Counter
from sklearn.model_selection import train_test_split
from enum import Enum


def calculate_dataset_mean_std(dataset, batch_size=64):
    """
    Calculate mean and std for the dataset
    Returns statistics for actual data distribution
    """
    # Create a dataloader without normalization to get raw pixel stats
    temp_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(
            num_output_channels=1),  # Keep as single channel for X-rays
        transforms.ToTensor()
    ])

    # Create temporary dataset with basic transform
    if hasattr(dataset, 'transform'):
        original_transform = dataset.transform
        dataset.transform = temp_transform

    loader = DataLoader(dataset,
                        batch_size=batch_size,
                        shuffle=False,
                        num_workers=2)

    mean = torch.zeros(1)  # Single channel for grayscale
    std = torch.zeros(1)
    total_samples = 0

    print("Calculating dataset statistics...")
    for i, (data, _) in enumerate(loader):
        batch_samples = data.size(0)
        # Flatten H and W dimensions, keep batch and channel
        data = data.view(batch_samples, data.size(1), -1)

        # Calculate mean and std for this batch
        mean += data.mean(2).sum(0)  # Sum across batch
        std += data.std(2).sum(0)  # Sum across batch
        total_samples += batch_samples

    # Average across all samples
    mean /= total_samples
    std /= total_samples

    # Restore original transform if it existed
    if hasattr(dataset, 'transform') and 'original_transform' in locals():
        dataset.transform = original_transform

    return mean.item(), std.item()

def calculate_dataset_mean_std_three_channels(dataset, batch_size=64):
    """
    Calculate mean and std for the dataset
    Returns statistics for actual data distribution
    """
    # Create a dataloader without normalization to get raw pixel stats
    temp_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(
            num_output_channels=3),  # Keep as single channel for X-rays
        transforms.ToTensor()
    ])

    # Create temporary dataset with basic transform
    if hasattr(dataset, 'transform'):
        original_transform = dataset.transform
        dataset.transform = temp_transform

    loader = DataLoader(dataset,
                        batch_size=batch_size,
                        shuffle=False,
                        num_workers=2)

    mean = torch.zeros(3)  # Single channel for grayscale
    std = torch.zeros(3)
    total_samples = 0

    print("Calculating dataset statistics...")
    for i, (data, _) in enumerate(loader):
        batch_samples = data.size(0)
        # Flatten H and W dimensions, keep batch and channel
        data = data.view(batch_samples, data.size(1), -1)

        # Calculate mean and std for this batch
        mean += data.mean(2).sum(0)  # Sum across batch
        std += data.std(2).sum(0)  # Sum across batch
        total_samples += batch_samples

    # Average across all samples
    mean /= total_samples
    std /= total_samples

    # Restore original transform if it existed
    if hasattr(dataset, 'transform') and 'original_transform' in locals():
        dataset.transform = original_transform

    return mean, std


class AugmentationType(Enum):
    NONE = "none"
    LIGHT = "light" 
    AGGRESSIVE = "aggressive"

def download_and_prepare_data_three_channels(augmentation_type: AugmentationType = AugmentationType.NONE):
    """
    Download and prepare chest X-ray dataset
    Using normalization based on image statistics to have values in range and centered around 0
    """
    data_path = kagglehub.dataset_download(
        "paultimothymooney/chest-xray-pneumonia")

    train_path = os.path.join(data_path, "chest_xray", "train")
    test_path = os.path.join(data_path, "chest_xray", "test")
    val_path = os.path.join(data_path, "chest_xray", "val")

    # Define transforms
    base_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),  # Change here
        transforms.ToTensor(),
    ])

    print("Creating temporary dataset to calculate statistics...")
    temp_train_dataset = datasets.ImageFolder(train_path,
                                              transform=base_transform)

    # Calculate dataset statistics
    dataset_mean, dataset_std = calculate_dataset_mean_std_three_channels(temp_train_dataset)
    print(
        f"Using custom normalization: mean={dataset_mean.tolist()}, std={dataset_std.tolist()}"
    )

    # Define final transform with custom normalization and aggeressive data augementation
    aggressive_aug_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),  # Change here
        transforms.RandAugment(
            magnitude=4,
            interpolation=transforms.InterpolationMode.BILINEAR,
            fill=int(dataset_mean[0].item() * 255)),
        transforms.ToTensor(),
        transforms.Normalize(mean=dataset_mean.tolist(),  # Convert tensor to list for 3 channels
                             std=dataset_std.tolist())
    ])

    # Define final transform with custom normalization and data augementation
    light_aug_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),  # Change here
        transforms.RandomAffine(
            degrees=10,  # Random rotation between -10 and +10 degrees
            translate=(
                0.1, 0.1
            ),  # Randomly shift image by up to 10% horizontally and vertically
            scale=(0.9, 1.1)  # Randomly zoom image between 90% and 110%
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=dataset_mean.tolist(),  # Convert tensor to list for 3 channels
                             std=dataset_std.tolist())
    ])

    # Define final transform with custom normalization without data augmenration
    no_aug_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),  # Change here
        transforms.ToTensor(),
        transforms.Normalize(mean=dataset_mean.tolist(),  # Convert tensor to list for 3 channels
                             std=dataset_std.tolist())
    ])

    # Select transform based on augmentation type
    if augmentation_type == AugmentationType.LIGHT:
        train_transform = light_aug_transform
    elif augmentation_type == AugmentationType.AGGRESSIVE:
        train_transform = aggressive_aug_transform
    else:  # AugmentationType.NONE
        train_transform = no_aug_transform

    # Create datasets
    train_dataset = datasets.ImageFolder(train_path, transform=train_transform)
    test_dataset = datasets.ImageFolder(test_path, transform=no_aug_transform)
    val_dataset = datasets.ImageFolder(val_path, transform=no_aug_transform)

    return train_dataset, test_dataset, val_dataset


def download_and_prepare_data(augmentation_type: AugmentationType = AugmentationType.NONE):
    """
    Download and prepare chest X-ray dataset
    Using normalization based on image statistics to have values in range and centered around 0
    """
    data_path = kagglehub.dataset_download(
        "paultimothymooney/chest-xray-pneumonia")

    train_path = os.path.join(data_path, "chest_xray", "train")
    test_path = os.path.join(data_path, "chest_xray", "test")
    val_path = os.path.join(data_path, "chest_xray", "val")

    # Define transforms
    base_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
    ])

    print("Creating temporary dataset to calculate statistics...")
    temp_train_dataset = datasets.ImageFolder(train_path,
                                              transform=base_transform)

    # Calculate dataset statistics
    dataset_mean, dataset_std = calculate_dataset_mean_std(temp_train_dataset)
    print(
        f"Using custom normalization: mean={dataset_mean:.4f}, std={dataset_std:.4f}"
    )

    # Define final transform with custom normalization and aggeressive data augementation
    aggressive_aug_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.RandAugment(
            magnitude=4,
            interpolation=transforms.InterpolationMode.BILINEAR,
            fill=int(dataset_mean * 255)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[dataset_mean], std=[dataset_std])
    ])

    # Define final transform with custom normalization and data augementation
    light_aug_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.RandomAffine(
            degrees=10,  # Random rotation between -10 and +10 degrees
            translate=(
                0.1, 0.1
            ),  # Randomly shift image by up to 10% horizontally and vertically
            scale=(0.9, 1.1)  # Randomly zoom image between 90% and 110%
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=[dataset_mean], std=[dataset_std])
    ])

    # Define final transform with custom normalization without data augmenration
    no_aug_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[dataset_mean], std=[dataset_std])
    ])

    # Select transform based on augmentation type
    if augmentation_type == AugmentationType.LIGHT:
        train_transform = light_aug_transform
    elif augmentation_type == AugmentationType.AGGRESSIVE:
        train_transform = aggressive_aug_transform  
    else:  # AugmentationType.NONE
        train_transform = no_aug_transform

    # Create datasets
    train_dataset = datasets.ImageFolder(train_path, transform=train_transform)
    test_dataset = datasets.ImageFolder(test_path, transform=no_aug_transform)
    val_dataset = datasets.ImageFolder(val_path, transform=no_aug_transform)

    return train_dataset, test_dataset, val_dataset


def calculate_class_counts(dataset):
    """Calculate class counts for binary classification dataset"""
    from collections import Counter

    # Handle both ImageFolder and Subset datasets
    if hasattr(dataset, 'targets'):
        targets = dataset.targets
    else:
        targets = [dataset.dataset[i][1] for i in dataset.indices]

    class_counts = Counter(targets)

    # For binary classification, return normal and pneumonia counts
    normal_count = class_counts[0]  # Assuming 0 = normal
    pneumonia_count = class_counts[1]  # Assuming 1 = pneumonia

    print(f"Dataset class distribution:")
    print(f"  - Normal cases: {normal_count}")
    print(f"  - Pneumonia cases: {pneumonia_count}")
    print(f"  - Total samples: {normal_count + pneumonia_count}")
    print(
        f"  - Class ratio (normal:pneumonia): {normal_count/pneumonia_count:.1f}:1"
    )

    return normal_count, pneumonia_count


def create_stratified_split(train_dataset,
                            val_dataset,
                            test_size=0.2,
                            random_state=42):
    """Create stratified train/validation split"""
    combined_dataset = ConcatDataset([train_dataset, val_dataset])

    indices = list(range(len(combined_dataset)))
    labels = [combined_dataset[i][1] for i in range(len(combined_dataset))]

    train_idx, val_idx = train_test_split(indices,
                                          test_size=test_size,
                                          stratify=labels,
                                          random_state=random_state)

    train_dataset_new = Subset(combined_dataset, train_idx)
    val_dataset_new = Subset(combined_dataset, val_idx)

    return train_dataset_new, val_dataset_new


def check_class_distribution(dataset, name):
    """Check and print class distribution"""
    if hasattr(dataset, 'targets'):
        targets = dataset.targets
    else:
        targets = [dataset.dataset[i][1] for i in dataset.indices]

    counter = Counter(targets)
    total = len(targets)
    print(f"{name}: Total={total}")
    for class_idx, count in counter.items():
        print(f"  Class {class_idx}: {count} ({100*count/total:.1f}%)")


def visualize_samples(dataset, num_samples=8):
    """Visualize sample images from dataset (handles both single and multi-channel)"""
    sample_loader = DataLoader(dataset, batch_size=1, shuffle=True)

    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    axes = axes.flatten()

    samples_collected = 0
    for img, label in sample_loader:
        if samples_collected >= num_samples:
            break

        # Handle both single and multi-channel images
        if img.size(1) == 1:  # Single channel (grayscale)
            # Denormalize using dataset statistics
            # Note: You'll need to pass the normalization stats to this function
            # For now, let's display the raw normalized values
            img_display = img[0, 0].cpu()  # Remove batch and channel dims
            axes[samples_collected].imshow(img_display, cmap='gray')
        else:  # Multi-channel (RGB)
            # Denormalize for visualization
            img_denorm = img * torch.tensor([0.229, 0.224, 0.225]).view(
                1, 3, 1, 1) + torch.tensor([0.485, 0.456, 0.406]).view(
                    1, 3, 1, 1)
            axes[samples_collected].imshow(img_denorm[0].permute(1, 2,
                                                                 0).clamp(
                                                                     0, 1))

        # Set title with class name
        class_name = dataset.classes[label[0]] if hasattr(
            dataset, 'classes') else f"Class {label[0]}"
        axes[samples_collected].set_title(f"{class_name}")
        axes[samples_collected].axis('off')

        samples_collected += 1

    # Hide unused subplots
    for i in range(samples_collected, len(axes)):
        axes[i].axis('off')

    plt.tight_layout()
    plt.show()


def visualize_normalization_effect(dataset, custom_mean=None, custom_std=None):
    """Compare original vs normalized images"""
    # Original transform (no normalization)
    original_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor()
    ])

    # Get a sample image
    sample_image = dataset.samples[0][0]  # Get path to first image
    pil_image = Image.open(sample_image)

    # Apply transforms
    img_original = original_transform(pil_image)

    if custom_mean is not None and custom_std is not None:
        normalized_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[custom_mean], std=[custom_std])
        ])
        img_normalized = normalized_transform(pil_image)
        norm_title = f'Custom Normalized\nmean={custom_mean:.3f}, std={custom_std:.3f}'
    else:
        # Use dataset's current transform
        img_normalized = dataset.transform(pil_image)
        norm_title = 'Current Normalization'

    # Display comparison
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Original
    axes[0].imshow(img_original.squeeze(), cmap='gray')
    axes[0].set_title(
        f'Original\nRange: [{img_original.min():.3f}, {img_original.max():.3f}]'
    )
    axes[0].axis('off')

    # Normalized
    axes[1].imshow(img_normalized.squeeze(), cmap='gray')
    axes[1].set_title(
        f'{norm_title}\nRange: [{img_normalized.min():.3f}, {img_normalized.max():.3f}]'
    )
    axes[1].axis('off')

    # Histogram comparison
    axes[2].hist(img_original.flatten().numpy(),
                 bins=50,
                 alpha=0.7,
                 label='Original',
                 density=True)
    axes[2].hist(img_normalized.flatten().numpy(),
                 bins=50,
                 alpha=0.7,
                 label='Normalized',
                 density=True)
    axes[2].set_xlabel('Pixel Value')
    axes[2].set_ylabel('Density')
    axes[2].set_title('Pixel Value Distribution')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()
