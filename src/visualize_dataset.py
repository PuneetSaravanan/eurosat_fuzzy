#!/usr/bin/env python3
"""
visualize_dataset.py
Generate a grid visualization of sample images from each class in the EuroSAT dataset.
"""

import os
import random
import argparse
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


def get_class_samples(data_root, num_samples=5, seed=42):
    """
    Get random sample images from each class.
    
    Args:
        data_root: Root directory containing class folders
        num_samples: Number of samples per class
        seed: Random seed for reproducibility
        
    Returns:
        dict: {class_name: [list of image paths]}
    """
    random.seed(seed)
    data_root = Path(data_root)
    
    class_samples = {}
    
    # Get all class directories
    class_dirs = sorted([d for d in data_root.iterdir() if d.is_dir()])
    
    for class_dir in class_dirs:
        class_name = class_dir.name
        
        # Get all image files
        image_files = list(class_dir.glob('*.jpg')) + list(class_dir.glob('*.png'))
        
        if len(image_files) == 0:
            print(f"Warning: No images found in {class_name}")
            continue
            
        # Sample random images
        samples = random.sample(image_files, min(num_samples, len(image_files)))
        class_samples[class_name] = samples
        
    return class_samples


def create_grid_visualization(class_samples, output_path, figsize=(20, 16)):
    """
    Create a grid visualization of sample images.
    
    Args:
        class_samples: Dictionary of {class_name: [image_paths]}
        output_path: Path to save the output image
        figsize: Figure size (width, height)
    """
    num_classes = len(class_samples)
    num_samples = max(len(samples) for samples in class_samples.values())
    
    # Create figure and axes
    fig, axes = plt.subplots(num_classes, num_samples, figsize=figsize)
    fig.suptitle('EuroSAT Dataset - Sample Images', 
                 fontsize=20, fontweight='bold', y=0.98)
    
    # Ensure axes is 2D array
    if num_classes == 1:
        axes = axes.reshape(1, -1)
    elif num_samples == 1:
        axes = axes.reshape(-1, 1)
    
    # Plot images
    for i, (class_name, image_paths) in enumerate(sorted(class_samples.items())):
        for j in range(num_samples):
            ax = axes[i, j]
            
            if j < len(image_paths):
                # Load and display image
                img = Image.open(image_paths[j])
                ax.imshow(img)
                ax.axis('off')
                
                # Add class name on the first image of each row
                if j == 0:
                    ax.text(-0.1, 0.5, class_name, 
                           transform=ax.transAxes,
                           fontsize=12, fontweight='bold',
                           verticalalignment='center',
                           horizontalalignment='right',
                           rotation=0)
            else:
                # Empty cell if not enough samples
                ax.axis('off')
    
    # Adjust layout
    plt.tight_layout(rect=[0.05, 0, 1, 0.97])
    
    # Save figure
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Grid visualization saved to: {output_path}")
    
    # Also display if in interactive mode
    plt.close()


def create_compact_grid(class_samples, output_path, samples_per_row=5):
    """
    Create a more compact grid with all classes in one large grid.
    
    Args:
        class_samples: Dictionary of {class_name: [image_paths]}
        output_path: Path to save the output image
        samples_per_row: Number of sample images per class (only used in grid style)
    """
    num_classes = len(class_samples)
    
    # Calculate grid dimensions for vertical layout
    cols = 2  # 2 images per row for vertical layout
    rows = (num_classes + cols - 1) // cols  # Ceiling division
    
    # Create figure with vertical aspect ratio
    fig = plt.figure(figsize=(10, 4 * rows))
    fig.suptitle('EuroSAT Dataset - Sample Images', 
                 fontsize=22, fontweight='bold', y=0.98)
    
    # Plot one image per class in a grid
    for idx, (class_name, image_paths) in enumerate(sorted(class_samples.items())):
        ax = plt.subplot(rows, cols, idx + 1)
        
        # Load and display the first image
        img = Image.open(image_paths[0])
        ax.imshow(img)
        ax.axis('off')
        
        # Add class name as title
        ax.set_title(class_name, fontsize=12, fontweight='bold', pad=8)
    
    # Hide unused subplots
    for idx in range(num_classes, rows * cols):
        ax = plt.subplot(rows, cols, idx + 1)
        ax.axis('off')
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    # Save
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Compact grid saved to: {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description='Generate grid visualization of EuroSAT dataset samples'
    )
    parser.add_argument(
        '--data_root',
        type=str,
        default='data/raw/EuroSAT_RGB',
        help='Root directory containing class folders'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='outputs/dataset_grid.png',
        help='Output path for the grid image'
    )
    parser.add_argument(
        '--num_samples',
        type=int,
        default=1,
        help='Number of samples per class'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility'
    )
    parser.add_argument(
        '--style',
        type=str,
        choices=['grid', 'compact'],
        default='compact',
        help='Visualization style: grid (separate rows) or compact (unified grid)'
    )
    
    args = parser.parse_args()
    
    # Validate data root exists
    if not os.path.exists(args.data_root):
        print(f"Error: Data root directory not found: {args.data_root}")
        return
    
    # Get sample images
    print(f"Collecting {args.num_samples} samples from each class...")
    class_samples = get_class_samples(args.data_root, args.num_samples, args.seed)
    
    if not class_samples:
        print("Error: No samples found!")
        return
    
    print(f"Found {len(class_samples)} classes:")
    for class_name, samples in sorted(class_samples.items()):
        print(f"  - {class_name}: {len(samples)} images")
    
    # Generate visualization
    print(f"\nGenerating {args.style} visualization...")
    if args.style == 'grid':
        create_grid_visualization(class_samples, args.output)
    else:
        create_compact_grid(class_samples, args.output, args.num_samples)
    
    print("Done!")


if __name__ == '__main__':
    main()
