import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
from pathlib import Path


def load_confusion_matrix(input_path):
    input_path = Path(input_path)
    
    if input_path.suffix == '.npy':
        # Load from numpy file
        cm = np.load(input_path)
        return cm, None
    
    elif input_path.suffix == '.txt':
        # Parse text file
        with open(input_path, 'r') as f:
            lines = f.readlines()
        
        # First line contains class names
        header = lines[0].strip()
        if header.startswith('pred→'):
            class_names = [c.strip() for c in header.split(',')[1:]]
        else:
            class_names = None
        
        # Parse matrix values
        cm_list = []
        for line in lines[1:]:
            if line.strip():
                parts = line.strip().split(',')
                values = [int(v.strip()) for v in parts[1:]]
                cm_list.append(values)
        
        cm = np.array(cm_list)
        return cm, class_names
    
    else:
        raise ValueError(f"Unsupported file format: {input_path.suffix}")


def plot_confusion_matrix(cm, class_names=None, output_path=None, 
                         normalize=False, title=None, figsize=(10, 8)):
    # Generate default class names if not provided
    if class_names is None:
        class_names = [f'Class {i}' for i in range(len(cm))]
    
    # Normalize if its been enabled
    if normalize:
        cm_display = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2f'
        title_suffix = ' (Normalized)'
    else:
        cm_display = cm
        fmt = 'd'
        title_suffix = ''
    
    # Create figure
    plt.figure(figsize=figsize)
    
    # Create heatmap
    sns.heatmap(cm_display, 
                annot=True, 
                fmt=fmt, 
                cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names,
                cbar_kws={'label': 'Count' if not normalize else 'Proportion'},
                linewidths=0.5,
                linecolor='gray')
    
    # Adds the Labels and title to the confusion matrix
    plt.ylabel('True Label', fontsize=12, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
    
    if title:
        plt.title(title + title_suffix, fontsize=14, fontweight='bold', pad=20)
    else:
        plt.title('Confusion Matrix' + title_suffix, fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    
    # Save if theres an arg for the output path
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to: {output_path}")
    
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description='Visualize confusion matrix from .npy or .txt file'
    )
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Path to confusion matrix file (.npy or .txt)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output path for the image (auto-generated if not provided)'
    )
    parser.add_argument(
        '--normalize',
        action='store_true',
        help='Normalize the confusion matrix'
    )
    parser.add_argument(
        '--title',
        type=str,
        default=None,
        help='Custom title for the plot'
    )
    parser.add_argument(
        '--figsize',
        type=str,
        default='10,8',
        help='Figure size as width,height (default: 10,8)'
    )
    parser.add_argument(
        '--class_names',
        type=str,
        default=None,
        help='Comma-separated class names (optional, will be read from .txt if available)'
    )
    
    args = parser.parse_args()
    
    # Checks for a  validate input file
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file not found: {args.input}")
        return
    
    # Loads the confusion matrix
    print(f"Loading confusion matrix from: {args.input}")
    cm, class_names_from_file = load_confusion_matrix(args.input)
    print(f"Confusion matrix shape: {cm.shape}")
    
    # Determine class names
    if args.class_names:
        class_names = [n.strip() for n in args.class_names.split(',')]
    elif class_names_from_file:
        class_names = class_names_from_file
    else:
        class_names = None
    
    # Determine output path
    if args.output:
        output_path = args.output
    else:
        # Auto-generate output path based on the input file so they go to the same spot 
        output_path = input_path.parent / f"{input_path.stem}_visualization.png"
    
    # Parse figure size
    figsize = tuple(map(float, args.figsize.split(',')))
    
    # Create visualization
    print("Creating visualization...")
    plot_confusion_matrix(
        cm, 
        class_names=class_names,
        output_path=output_path,
        normalize=args.normalize,
        title=args.title,
        figsize=figsize
    )
    
    # Also creates a normalized version
    if not args.normalize:
        normalized_output = Path(output_path).parent / f"{Path(output_path).stem}_normalized.png"
        print("Creating normalized version...")
        plot_confusion_matrix(
            cm, 
            class_names=class_names,
            output_path=normalized_output,
            normalize=True,
            title=args.title,
            figsize=figsize
        )
    
    print("Done!")


if __name__ == '__main__':
    main()
