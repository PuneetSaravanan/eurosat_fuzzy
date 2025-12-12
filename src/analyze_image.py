#!/usr/bin/env python3
"""
analyze_image.py
Analyze a single image and display its fuzzy membership values.
"""

import argparse
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

from src.features.rgb_indices import extract_rgb_indices_features
from src.features.texture import extract_texture_features
from src.fuzzy.membership import load_fuzzy_config
from src.fuzzy.infer import infer_scores, predict_class, _load_config_or_defaults


def extract_image_features(image_path, image_size=64):
    """
    Extract all features from an image.
    
    Args:
        image_path: Path to the image file
        image_size: Size to resize the image for feature extraction
        
    Returns:
        dict: Feature dictionary
    """
    img = Image.open(image_path)
    
    # Extract features
    features = {}
    features.update(extract_rgb_indices_features(img, image_size=image_size))
    features.update(extract_texture_features(img, image_size=image_size))
    features['path'] = str(Path(image_path).resolve())
    
    return features


def analyze_image_memberships(image_path, config_path='configs/fuzzy.yaml', image_size=64):
    """
    Analyze an image and compute all membership values.
    
    Args:
        image_path: Path to the image
        config_path: Path to fuzzy config
        image_size: Image size for feature extraction
        
    Returns:
        dict: Analysis results with features, memberships, and predictions
    """
    # Extract features
    print(f"Extracting features from: {image_path}")
    features = extract_image_features(image_path, image_size)
    
    # Load fuzzy config
    variables, rules, and_op = _load_config_or_defaults(config_path)
    
    # Calculate membership values for each variable
    memberships = {}
    relevant_features = {}
    
    for var_name, var in variables.items():
        feature_name = var.feature
        if feature_name in features:
            feature_value = features[feature_name]
            relevant_features[feature_name] = feature_value
            
            # Calculate membership for each set
            var_memberships = {}
            for set_name, fuzzy_set in var.sets.items():
                membership_value = fuzzy_set.degree(feature_value)
                var_memberships[set_name] = float(membership_value)
            
            memberships[var_name] = {
                'feature': feature_name,
                'value': float(feature_value),
                'memberships': var_memberships
            }
    
    # Run fuzzy inference to get class scores
    scores, rule_activations = infer_scores(features, variables, rules, and_operator=and_op)
    pred_class_id, pred_class_name = predict_class(scores)
    
    return {
        'image_path': str(image_path),
        'features': relevant_features,
        'memberships': memberships,
        'class_scores': {k: float(v) for k, v in scores.items()},
        'prediction': pred_class_name,
        'rule_activations': rule_activations
    }


def print_analysis(results):
    """
    Pretty print the analysis results.
    
    Args:
        results: Analysis results dictionary
    """
    print("\n" + "="*70)
    print(f"IMAGE ANALYSIS: {Path(results['image_path']).name}")
    print("="*70)
    
    print("\n📊 FEATURE VALUES:")
    print("-" * 70)
    for feature_name, value in results['features'].items():
        print(f"  {feature_name:20s}: {value:8.4f}")
    
    print("\n🔍 FUZZY MEMBERSHIP VALUES:")
    print("-" * 70)
    for var_name, var_data in results['memberships'].items():
        print(f"\n  {var_name} (feature: {var_data['feature']})")
        print(f"    Feature value: {var_data['value']:.4f}")
        print(f"    Memberships:")
        for set_name, membership in var_data['memberships'].items():
            bar_length = int(membership * 30)
            bar = "█" * bar_length + "░" * (30 - bar_length)
            print(f"      {set_name:10s}: {membership:.4f} {bar}")
    
    print("\nCLASS SCORES (Fuzzy Inference Output):")
    print("-" * 70)
    max_score = max(results['class_scores'].values())
    for class_name, score in sorted(results['class_scores'].items(), key=lambda x: -x[1]):
        bar_length = int(score * 40) if max_score > 0 else 0
        bar = "█" * bar_length + "░" * (40 - bar_length)
        marker = " ← PREDICTED" if class_name == results['prediction'] else ""
        print(f"  {class_name:12s}: {score:8.4f} {bar}{marker}")
    
    print("\nFINAL PREDICTION:", results['prediction'])
    print("="*70 + "\n")


def visualize_analysis(results, output_path=None):
    """
    Create a visualization of the analysis.
    
    Args:
        results: Analysis results dictionary
        output_path: Optional path to save the visualization
    """
    fig = plt.figure(figsize=(16, 10))
    
    # Load and display the image
    img = Image.open(results['image_path'])
    ax1 = plt.subplot(2, 3, 1)
    ax1.imshow(img)
    ax1.set_title(f"Input Image\n{Path(results['image_path']).name}", fontweight='bold', fontsize=11)
    ax1.axis('off')
    
    # Membership values for each variable
    subplot_idx = 4
    for var_name, var_data in results['memberships'].items():
        if subplot_idx > 6:
            break
        
        ax = plt.subplot(2, 3, subplot_idx)
        sets = list(var_data['memberships'].keys())
        values = list(var_data['memberships'].values())
        colors = plt.cm.Set2(range(len(sets)))
        
        bars = ax.barh(sets, values, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
        ax.set_xlim(0, 1.0)
        ax.set_xlabel('Membership Degree', fontsize=10, fontweight='bold')
        ax.set_title(f'{var_name}\n({var_data["feature"]} = {var_data["value"]:.3f})', 
                    fontsize=10, fontweight='bold')
        ax.grid(axis='x', alpha=0.3, linestyle='--')
        
        # Add value labels
        for i, (bar, val) in enumerate(zip(bars, values)):
            ax.text(val + 0.02, i, f'{val:.3f}', va='center', fontsize=9, fontweight='bold')
        
        subplot_idx += 1
    
    # Class scores
    ax_scores = plt.subplot(2, 3, (2, 3))
    classes = list(results['class_scores'].keys())
    scores = list(results['class_scores'].values())
    colors_pred = ['#2ecc71' if c == results['prediction'] else '#3498db' for c in classes]
    
    bars = ax_scores.bar(classes, scores, color=colors_pred, alpha=0.8, edgecolor='black', linewidth=2)
    ax_scores.set_ylabel('Fuzzy Score', fontsize=11, fontweight='bold')
    ax_scores.set_title('Class Prediction Scores', fontsize=12, fontweight='bold', pad=15)
    ax_scores.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Add value labels on bars
    for bar, score in zip(bars, scores):
        height = bar.get_height()
        ax_scores.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                      f'{score:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # Add prediction text
    ax_scores.text(0.5, 0.95, f'Prediction: {results["prediction"]}', 
                  transform=ax_scores.transAxes, fontsize=12, fontweight='bold',
                  bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7),
                  ha='center', va='top')
    
    plt.suptitle('Fuzzy Logic Image Analysis', fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    
    if output_path:
        plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
        print(f"\nVisualization saved to: {output_path}")
    
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description='Analyze a single image and display fuzzy membership values'
    )
    parser.add_argument(
        '--image',
        type=str,
        required=True,
        help='Path to the image file'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='configs/fuzzy.yaml',
        help='Path to fuzzy configuration file'
    )
    parser.add_argument(
        '--image_size',
        type=int,
        default=64,
        help='Image size for feature extraction'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output path for visualization (optional)'
    )
    parser.add_argument(
        '--no-plot',
        action='store_true',
        help='Skip visualization, only print results'
    )
    
    args = parser.parse_args()
    
    # Validate image path
    if not Path(args.image).exists():
        print(f"Error: Image not found: {args.image}")
        sys.exit(1)
    
    # Validate config path
    if not Path(args.config).exists():
        print(f"Error: Config file not found: {args.config}")
        sys.exit(1)
    
    # Analyze image
    results = analyze_image_memberships(args.image, args.config, args.image_size)
    
    # Print results
    print_analysis(results)
    
    # Create visualization
    if not args.no_plot:
        output_path = args.output
        if output_path is None:
            output_dir = Path('outputs/analysis')
            output_dir.mkdir(parents=True, exist_ok=True)
            image_name = Path(args.image).stem
            output_path = output_dir / f'analysis_{image_name}.png'
        
        visualize_analysis(results, output_path)


if __name__ == '__main__':
    main()
