#!/usr/bin/env python3
"""
train_knn.py
Train and evaluate KNN classifier on EuroSAT dataset.
"""

import argparse
import yaml
from pathlib import Path
import numpy as np
import pandas as pd
from typing import Dict, Tuple

from src.models.knn_classifier import KNNClassifier, calculate_metrics
from src.features.rgb_indices import extract_rgb_indices_features
from src.features.texture import extract_texture_features
from PIL import Image


# Mapping from original 10 classes to 3 super-classes
CLASS_MAPPING = {
    'AnnualCrop': 0,      # Vegetation
    'Forest': 0,          # Vegetation
    'HerbaceousVegetation': 0,  # Vegetation
    'Pasture': 0,         # Vegetation
    'PermanentCrop': 0,   # Vegetation
    'River': 1,           # Water
    'SeaLake': 1,         # Water
    'Highway': 2,         # Urban
    'Industrial': 2,      # Urban
    'Residential': 2      # Urban
}

CLASS_NAMES = {0: 'Vegetation', 1: 'Water', 2: 'Urban'}


def load_dataset(data_dir: str, image_size: int = 64) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Load dataset and extract features.
    
    Args:
        data_dir: Root directory containing class folders
        image_size: Image size for feature extraction
        
    Returns:
        Tuple of (dataframe, features, labels)
    """
    data_dir = Path(data_dir)
    
    # Collect all images
    all_data = []
    for class_folder in data_dir.iterdir():
        if not class_folder.is_dir():
            continue
        
        class_name = class_folder.name
        if class_name not in CLASS_MAPPING:
            continue
        
        label = CLASS_MAPPING[class_name]
        
        for img_path in class_folder.glob('*.jpg'):
            all_data.append({
                'path': str(img_path),
                'original_class': class_name,
                'label': label
            })
    
    print(f"Found {len(all_data)} images")
    
    # Extract features for all images
    features_list = []
    labels_list = []
    
    for i, item in enumerate(all_data):
        if (i + 1) % 500 == 0:
            print(f"Processing {i+1}/{len(all_data)}...")
        
        try:
            img = Image.open(item['path'])
            features = {}
            features.update(extract_rgb_indices_features(img, image_size=image_size))
            features.update(extract_texture_features(img, image_size=image_size))
            
            features_list.append(features)
            labels_list.append(item['label'])
        except Exception as e:
            print(f"Error processing {item['path']}: {e}")
    
    # Convert to DataFrame and arrays
    df = pd.DataFrame(all_data[:len(features_list)])
    features_df = pd.DataFrame(features_list)
    
    # Select only numeric features
    feature_cols = [col for col in features_df.columns if col != 'path']
    X = features_df[feature_cols].values
    y = np.array(labels_list)
    
    print(f"\nDataset shape: {X.shape}")
    print(f"Feature columns: {len(feature_cols)}")
    print(f"Class distribution: {dict(zip(*np.unique(y, return_counts=True)))}")
    
    return df, X, y, feature_cols


def stratified_split(X: np.ndarray, y: np.ndarray, 
                     split: Tuple[float, float, float] = (0.7, 0.15, 0.15),
                     seed: int = 42) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """
    Perform stratified split of the dataset.
    
    Args:
        X: Features
        y: Labels
        split: Train/val/test split ratios
        seed: Random seed
        
    Returns:
        Dictionary with train/val/test splits
    """
    rng = np.random.default_rng(seed)
    
    # Group by class
    indices_by_class = {}
    for i in range(len(y)):
        label = y[i]
        if label not in indices_by_class:
            indices_by_class[label] = []
        indices_by_class[label].append(i)
    
    # Split each class
    train_indices, val_indices, test_indices = [], [], []
    
    for label, indices in indices_by_class.items():
        indices = np.array(indices)
        rng.shuffle(indices)
        
        n = len(indices)
        n_train = int(n * split[0])
        n_val = int(n * split[1])
        
        train_indices.extend(indices[:n_train])
        val_indices.extend(indices[n_train:n_train + n_val])
        test_indices.extend(indices[n_train + n_val:])
    
    # Convert to arrays and shuffle
    train_indices = np.array(train_indices)
    val_indices = np.array(val_indices)
    test_indices = np.array(test_indices)
    
    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    rng.shuffle(test_indices)
    
    return {
        'train': (X[train_indices], y[train_indices]),
        'val': (X[val_indices], y[val_indices]),
        'test': (X[test_indices], y[test_indices])
    }


def save_metrics(metrics: Dict, output_path: str, split_name: str):
    """Save metrics to file."""
    output_path = Path(output_path)
    
    with open(output_path, 'w') as f:
        f.write(f"{split_name.upper()} SET METRICS\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Accuracy:        {metrics['accuracy']:.4f}\n")
        f.write(f"Macro Precision: {metrics['macro_precision']:.4f}\n")
        f.write(f"Macro Recall:    {metrics['macro_recall']:.4f}\n")
        f.write(f"Macro F1:        {metrics['macro_f1']:.4f}\n\n")
        
        f.write("Per-Class Metrics:\n")
        f.write("-" * 50 + "\n")
        for i, name in CLASS_NAMES.items():
            f.write(f"\n{name}:\n")
            f.write(f"  Precision: {metrics[f'precision_{name}']:.4f}\n")
            f.write(f"  Recall:    {metrics[f'recall_{name}']:.4f}\n")
            f.write(f"  F1 Score:  {metrics[f'f1_{name}']:.4f}\n")
    
    print(f"Metrics saved to: {output_path}")


def save_confusion_matrix(cm: np.ndarray, output_dir: Path, split_name: str):
    """Save confusion matrix."""
    # Save as numpy array
    np.save(output_dir / f'confusion_matrix_{split_name}.npy', cm)
    
    # Save as text
    txt_path = output_dir / f'confusion_matrix_{split_name}.txt'
    with open(txt_path, 'w') as f:
        f.write("pred→," + ",".join(CLASS_NAMES.values()) + "\n")
        for i, row in enumerate(cm):
            f.write(CLASS_NAMES[i] + "," + ",".join(map(str, row)) + "\n")
    
    print(f"Confusion matrix saved to: {txt_path}")


def main():
    parser = argparse.ArgumentParser(description='Train KNN classifier')
    parser.add_argument('--data_dir', type=str, default='data/raw/EuroSAT_RGB',
                       help='Directory containing the dataset')
    parser.add_argument('--output_dir', type=str, default='outputs/run_knn',
                       help='Output directory for results')
    parser.add_argument('--k', type=int, default=5,
                       help='Number of neighbors')
    parser.add_argument('--distance', type=str, default='euclidean',
                       choices=['euclidean', 'manhattan', 'cosine'],
                       help='Distance metric')
    parser.add_argument('--image_size', type=int, default=64,
                       help='Image size for feature extraction')
    parser.add_argument('--split', type=str, default='0.7,0.15,0.15',
                       help='Train/val/test split ratios')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--config', type=str, default=None,
                       help='Path to config file (optional)')
    
    args = parser.parse_args()
    
    # Load config if provided
    if args.config and Path(args.config).exists():
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
        k = config.get('k', args.k)
        distance = config.get('distance_metric', args.distance)
        output_dir = config.get('out_dir', args.output_dir)
    else:
        k = args.k
        distance = args.distance
        output_dir = args.output_dir
    
    # Parse split
    split = tuple(map(float, args.split.split(',')))
    
    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("="*70)
    print("KNN CLASSIFIER TRAINING")
    print("="*70)
    print(f"K: {k}")
    print(f"Distance metric: {distance}")
    print(f"Image size: {args.image_size}")
    print(f"Split: {split}")
    print(f"Seed: {args.seed}")
    print(f"Output: {output_dir}")
    print("="*70 + "\n")
    
    # Load dataset
    print("Loading dataset...")
    df, X, y, feature_cols = load_dataset(args.data_dir, args.image_size)
    
    # Normalize features
    print("\nNormalizing features...")
    X_mean = X.mean(axis=0)
    X_std = X.std(axis=0) + 1e-8
    X = (X - X_mean) / X_std
    
    # Split dataset
    print("\nSplitting dataset...")
    splits = stratified_split(X, y, split, args.seed)
    X_train, y_train = splits['train']
    X_val, y_val = splits['val']
    X_test, y_test = splits['test']
    
    print(f"Train: {len(X_train)} samples")
    print(f"Val:   {len(X_val)} samples")
    print(f"Test:  {len(X_test)} samples")
    
    # Train KNN
    print("\nTraining KNN classifier...")
    model = KNNClassifier(k=k, distance_metric=distance)
    model.fit(X_train, y_train, feature_names=feature_cols, class_names=CLASS_NAMES)
    
    # Evaluate on validation set
    print("\nEvaluating on validation set...")
    y_val_pred = model.predict(X_val)
    val_metrics = calculate_metrics(y_val, y_val_pred, CLASS_NAMES)
    print(f"Validation Accuracy: {val_metrics['accuracy']:.4f}")
    
    # Save validation metrics
    save_metrics(val_metrics, output_dir / 'VAL_METRICS.txt', 'validation')
    save_confusion_matrix(val_metrics['confusion_matrix'], output_dir, 'val')
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    y_test_pred = model.predict(X_test)
    test_metrics = calculate_metrics(y_test, y_test_pred, CLASS_NAMES)
    print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
    
    # Save test metrics
    save_metrics(test_metrics, output_dir / 'TEST_METRICS.txt', 'test')
    save_confusion_matrix(test_metrics['confusion_matrix'], output_dir, 'test')
    
    # Save model
    model_path = output_dir / 'knn_model.pkl'
    model.save(model_path)
    
    # Save normalization parameters
    norm_path = output_dir / 'normalization.npz'
    np.savez(norm_path, mean=X_mean, std=X_std, feature_names=feature_cols)
    print(f"Normalization parameters saved to: {norm_path}")
    
    print("\n" + "="*70)
    print("TRAINING COMPLETE")
    print("="*70)
    print(f"\nTest Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Test Macro F1: {test_metrics['macro_f1']:.4f}")
    print(f"\nResults saved to: {output_dir}")


if __name__ == '__main__':
    main()
