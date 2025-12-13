#!/usr/bin/env python3
"""
train_kmeans.py
Use K-means clustering to automatically label EuroSAT data into 3 classes,
then train a neural network on those labels.
"""

import argparse
import yaml
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from typing import Dict, Tuple
from itertools import permutations
from sklearn.cluster import KMeans
from sklearn.metrics import confusion_matrix, accuracy_score, precision_recall_fscore_support

import torch

from src.features.rgb_indices import extract_rgb_indices_features
from src.features.texture import extract_texture_features
from src.train import run_training
from PIL import Image


# Original 10 EuroSAT classes
ORIGINAL_CLASSES = {
    0: 'AnnualCrop',
    1: 'Forest',
    2: 'HerbaceousVegetation',
    3: 'Highway',
    4: 'Industrial',
    5: 'Pasture',
    6: 'PermanentCrop',
    7: 'Residential',
    8: 'River',
    9: 'SeaLake'
}

# Target 3 super-classes (to be learned)
SUPER_CLASS_NAMES = {0: 'Vegetation', 1: 'Water', 2: 'Urban'}


def load_dataset(data_dir: str, image_size: int = 64) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, list]:
    """
    Load dataset and extract features with original 10-class labels.
    
    Args:
        data_dir: Root directory containing class folders
        image_size: Image size for feature extraction
        
    Returns:
        Tuple of (dataframe, features, labels, feature_cols)
    """
    data_dir = Path(data_dir)
    
    # Create class name to ID mapping
    class_name_to_id = {name: idx for idx, name in ORIGINAL_CLASSES.items()}
    
    # Collect all images
    all_data = []
    for class_folder in data_dir.iterdir():
        if not class_folder.is_dir():
            continue
        
        class_name = class_folder.name
        if class_name not in class_name_to_id:
            continue
        
        label = class_name_to_id[class_name]
        
        for img_path in class_folder.glob('*.jpg'):
            all_data.append({
                'path': str(img_path),
                'original_class': class_name,
                'label': label
            })
    
    print(f"Found {len(all_data)} images across {len(ORIGINAL_CLASSES)} classes")
    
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
    print(f"Class distribution:")
    for class_id, count in sorted(zip(*np.unique(y, return_counts=True))):
        print(f"  {ORIGINAL_CLASSES[class_id]}: {count}")
    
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
        'test': (X[test_indices], y[test_indices]),
        'train_indices': train_indices,
        'val_indices': val_indices,
        'test_indices': test_indices
    }


def calculate_clustering_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: Dict[int, str]) -> Dict:
    """
    Calculate clustering evaluation metrics.
    
    Args:
        y_true: True labels (original 10 classes)
        y_pred: Predicted cluster labels (3 clusters)
        class_names: Dictionary mapping cluster IDs to names
        
    Returns:
        Dictionary of metrics
    """
    # Find best alignment between clusters and true super-classes
    # Manual mapping for EuroSAT: Vegetation (0-4,5,6), Water (8,9), Urban (3,4,7)
    true_super_classes = {
        0: 0, 1: 0, 2: 0, 5: 0, 6: 0,  # Vegetation classes
        8: 1, 9: 1,  # Water classes
        3: 2, 4: 2, 7: 2  # Urban classes
    }
    y_true_super = np.array([true_super_classes[label] for label in y_true])
    
    # Try all possible permutations to find best alignment
    best_acc = 0
    best_perm = None
    
    for perm in permutations(range(3)):
        y_pred_aligned = np.array([perm[label] for label in y_pred])
        acc = accuracy_score(y_true_super, y_pred_aligned)
        if acc > best_acc:
            best_acc = acc
            best_perm = perm
    
    # Apply best alignment
    y_pred_aligned = np.array([best_perm[label] for label in y_pred])
    
    # Calculate metrics
    accuracy = accuracy_score(y_true_super, y_pred_aligned)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true_super, y_pred_aligned, average=None, zero_division=0
    )
    macro_precision = precision.mean()
    macro_recall = recall.mean()
    macro_f1 = f1.mean()
    
    cm = confusion_matrix(y_true_super, y_pred_aligned)
    
    metrics = {
        'accuracy': accuracy,
        'macro_precision': macro_precision,
        'macro_recall': macro_recall,
        'macro_f1': macro_f1,
        'confusion_matrix': cm,
        'cluster_alignment': best_perm
    }
    
    # Per-class metrics
    for i, name in class_names.items():
        metrics[f'precision_{name}'] = precision[i]
        metrics[f'recall_{name}'] = recall[i]
        metrics[f'f1_{name}'] = f1[i]
    
    return metrics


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
        for i, name in SUPER_CLASS_NAMES.items():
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
        f.write("pred→," + ",".join(SUPER_CLASS_NAMES.values()) + "\n")
        for i, row in enumerate(cm):
            f.write(SUPER_CLASS_NAMES[i] + "," + ",".join(map(str, row)) + "\n")
    
    print(f"Confusion matrix saved to: {txt_path}")


def save_cluster_info(kmeans: KMeans, y_original: np.ndarray, output_dir: Path):
    """Save clustering information and statistics."""
    info_path = output_dir / 'cluster_info.txt'
    
    # Count original classes in each cluster
    cluster_composition = {}
    for cluster_id in range(3):
        cluster_mask = (kmeans.labels_ == cluster_id)
        original_labels = y_original[cluster_mask]
        counts = {}
        for orig_id in np.unique(original_labels):
            counts[ORIGINAL_CLASSES[orig_id]] = int(np.sum(original_labels == orig_id))
        cluster_composition[cluster_id] = counts
    
    with open(info_path, 'w') as f:
        f.write("K-MEANS CLUSTERING RESULTS\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Number of clusters: {kmeans.n_clusters}\n")
        f.write(f"Inertia: {kmeans.inertia_:.2f}\n\n")
        
        f.write("Cluster Composition (by original classes):\n")
        f.write("-" * 60 + "\n")
        for cluster_id in sorted(cluster_composition.keys()):
            f.write(f"\nCluster {cluster_id}:\n")
            total = sum(cluster_composition[cluster_id].values())
            f.write(f"  Total samples: {total}\n")
            for class_name, count in sorted(cluster_composition[cluster_id].items(), 
                                           key=lambda x: x[1], reverse=True):
                pct = 100 * count / total
                f.write(f"  {class_name}: {count} ({pct:.1f}%)\n")
    
    print(f"Cluster info saved to: {info_path}")


def save_kmeans_labels_as_csv(output_dir: Path, split_data: Dict, cluster_labels: Dict) -> Dict[str, str]:
    """Save K-means cluster labels as CSV files (similar to fuzzy labels)."""
    csv_paths = {}
    for split_name in ['train', 'val', 'test']:
        paths = split_data[split_name]['paths']
        labels = cluster_labels[split_name]
        
        df = pd.DataFrame({
            'path': paths,
            'label': labels
        })
        
        csv_path = output_dir / f'kmeans_{split_name}.csv'
        df.to_csv(csv_path, index=False)
        csv_paths[split_name] = str(csv_path)
        print(f"Saved {split_name} labels: {csv_path}")
    
    return csv_paths


def main():
    parser = argparse.ArgumentParser(description='K-means labeling + Neural Network training')
    parser.add_argument('--data_dir', type=str, default='data/raw/EuroSAT_RGB',
                       help='Directory containing the dataset')
    parser.add_argument('--output_dir', type=str, default='outputs/run_kmeans',
                       help='Output directory for results')
    parser.add_argument('--image_size', type=int, default=64,
                       help='Image size for feature extraction and training')
    parser.add_argument('--split', type=str, default='0.7,0.15,0.15',
                       help='Train/val/test split ratios')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--config', type=str, default=None,
                       help='Path to config file (optional)')
    parser.add_argument('--data_config', type=str, default='configs/data.yaml',
                       help='Path to data config for neural network training')
    parser.add_argument('--model_config', type=str, default='configs/model_baseline.yaml',
                       help='Path to model config for neural network training')
    parser.add_argument('--skip_nn_training', action='store_true',
                       help='Skip neural network training, only do K-means labeling')
    
    args = parser.parse_args()
    
    # Load config if provided
    if args.config and Path(args.config).exists():
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
        output_dir = config.get('out_dir', args.output_dir)
    else:
        output_dir = args.output_dir
    
    # Parse split
    split = tuple(map(float, args.split.split(',')))
    
    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("="*70)
    print("K-MEANS LABELING + NEURAL NETWORK TRAINING")
    print("="*70)
    print(f"Number of clusters: 3")
    print(f"Image size: {args.image_size}")
    print(f"Split: {split}")
    print(f"Seed: {args.seed}")
    print(f"Output: {output_dir}")
    print("="*70 + "\n")
    
    # =====================================================================
    # STEP 1: K-MEANS CLUSTERING TO LABEL DATA
    # =====================================================================
    
    print("\n" + "="*70)
    print("STEP 1: K-MEANS CLUSTERING FOR AUTO-LABELING")
    print("="*70)
    
    # Load dataset with original 10-class labels and image paths
    print("\nLoading dataset...")
    df, X, y, feature_cols = load_dataset(args.data_dir, args.image_size)
    
    # Store image paths for later
    all_paths = df['path'].tolist()
    
    # Normalize features
    print("\nNormalizing features...")
    X_mean = X.mean(axis=0)
    X_std = X.std(axis=0) + 1e-8
    X_normalized = (X - X_mean) / X_std
    
    # Split dataset
    print("\nSplitting dataset...")
    splits = stratified_split(X_normalized, y, split, args.seed)
    X_train, y_train = splits['train']
    X_val, y_val = splits['val']
    X_test, y_test = splits['test']
    
    # Get indices for path mapping
    train_indices = splits['train_indices']
    val_indices = splits['val_indices']
    test_indices = splits['test_indices']
    
    print(f"\nSplit sizes:")
    print(f"  Train: {len(X_train)} samples")
    print(f"  Val:   {len(X_val)} samples")
    print(f"  Test:  {len(X_test)} samples")
    
    # Train K-means clustering on training set
    print(f"\nTraining K-means clustering (k=3)...")
    kmeans = KMeans(n_clusters=3, random_state=args.seed, n_init=10, max_iter=300, verbose=0)
    kmeans.fit(X_train)
    
    # Predict clusters for all splits
    y_train_clusters = kmeans.predict(X_train)
    y_val_clusters = kmeans.predict(X_val)
    y_test_clusters = kmeans.predict(X_test)
    
    print(f"K-means training complete. Inertia: {kmeans.inertia_:.2f}")
    
    # Prepare split data with paths and cluster labels
    split_data = {
        'train': {'paths': [all_paths[i] for i in train_indices], 'original_labels': y_train},
        'val': {'paths': [all_paths[i] for i in val_indices], 'original_labels': y_val},
        'test': {'paths': [all_paths[i] for i in test_indices], 'original_labels': y_test}
    }
    
    cluster_labels = {
        'train': y_train_clusters,
        'val': y_val_clusters,
        'test': y_test_clusters
    }
    
    # Save K-means labels as CSV files
    print("\nSaving K-means labels...")
    csv_paths = save_kmeans_labels_as_csv(output_dir, split_data, cluster_labels)
    
    # Save cluster analysis
    X_all = np.vstack([X_train, X_val, X_test])
    y_all = np.concatenate([y_train, y_val, y_test])
    kmeans_all = KMeans(n_clusters=3, random_state=args.seed, n_init=10)
    kmeans_all.fit(X_all)
    save_cluster_info(kmeans_all, y_all, output_dir)
    
    # Evaluate clustering quality
    print("\nEvaluating K-means clustering quality...")
    val_metrics = calculate_clustering_metrics(y_val, y_val_clusters, SUPER_CLASS_NAMES)
    test_metrics = calculate_clustering_metrics(y_test, y_test_clusters, SUPER_CLASS_NAMES)
    
    print(f"  Val Accuracy: {val_metrics['accuracy']:.4f}")
    print(f"  Test Accuracy: {test_metrics['accuracy']:.4f}")
    
    save_metrics(val_metrics, output_dir / 'KMEANS_VAL_METRICS.txt', 'validation')
    save_metrics(test_metrics, output_dir / 'KMEANS_TEST_METRICS.txt', 'test')
    
    # Save the K-means model
    model_path = output_dir / 'kmeans_model.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(kmeans, f)
    print(f"K-means model saved to: {model_path}")
    
    print("\n" + "="*70)
    print("K-MEANS LABELING COMPLETE")
    print("="*70)
    
    # =====================================================================
    # STEP 2: TRAIN NEURAL NETWORK ON K-MEANS LABELS
    # =====================================================================
    
    if not args.skip_nn_training:
        print("\n" + "="*70)
        print("STEP 2: TRAINING NEURAL NETWORK ON K-MEANS LABELS")
        print("="*70)
        
        # Load configs for neural network training
        with open(args.data_config, 'r') as f:
            data_cfg = yaml.safe_load(f)
        with open(args.model_config, 'r') as f:
            model_cfg = yaml.safe_load(f)
        
        # Update data config to use K-means labels
        data_cfg['root'] = args.data_dir
        data_cfg['fuzzy_csv_train'] = csv_paths['train']
        data_cfg['fuzzy_csv_val'] = csv_paths['val']
        data_cfg['fuzzy_csv_test'] = csv_paths['test']
        data_cfg['image_size'] = args.image_size
        data_cfg['seed'] = args.seed
        data_cfg['split'] = list(split)
        
        # Update model config to save in the same output directory
        model_cfg['out_dir'] = str(output_dir)
        
        print("\nStarting neural network training...")
        run_training(data_cfg, model_cfg)
        
        print("\n" + "="*70)
        print("TRAINING COMPLETE")
        print("="*70)
        print(f"\nResults saved to: {output_dir}")
    else:
        print("\nSkipping neural network training (--skip_nn_training flag set)")
        print(f"\nK-means labels saved to: {output_dir}")
        print(f"  Train: {csv_paths['train']}")
        print(f"  Val:   {csv_paths['val']}")
        print(f"  Test:  {csv_paths['test']}")


if __name__ == '__main__':
    main()
