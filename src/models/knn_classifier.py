#!/usr/bin/env python3
"""
knn_classifier.py
K-Nearest Neighbors classifier for EuroSAT using extracted features.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import pickle
from pathlib import Path


class KNNClassifier:
    """
    Simple K-Nearest Neighbors classifier.
    """
    
    def __init__(self, k: int = 5, distance_metric: str = 'euclidean'):
        """
        Initialize KNN classifier.
        
        Args:
            k: Number of nearest neighbors
            distance_metric: Distance metric ('euclidean', 'manhattan', 'cosine')
        """
        self.k = k
        self.distance_metric = distance_metric
        self.X_train = None
        self.y_train = None
        self.feature_names = None
        self.class_names = None
        self.fitted = False
    
    def _calculate_distance(self, x1: np.ndarray, x2: np.ndarray) -> float:
        """Calculate distance between two samples."""
        if self.distance_metric == 'euclidean':
            return np.sqrt(np.sum((x1 - x2) ** 2))
        elif self.distance_metric == 'manhattan':
            return np.sum(np.abs(x1 - x2))
        elif self.distance_metric == 'cosine':
            dot_product = np.dot(x1, x2)
            norm_x1 = np.linalg.norm(x1)
            norm_x2 = np.linalg.norm(x2)
            return 1 - (dot_product / (norm_x1 * norm_x2 + 1e-10))
        else:
            raise ValueError(f"Unknown distance metric: {self.distance_metric}")
    
    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: Optional[List[str]] = None,
            class_names: Optional[Dict[int, str]] = None):
        """
        Fit the KNN classifier.
        
        Args:
            X: Training features, shape (n_samples, n_features)
            y: Training labels, shape (n_samples,)
            feature_names: List of feature names
            class_names: Dictionary mapping class IDs to names
        """
        self.X_train = np.array(X, dtype=np.float32)
        self.y_train = np.array(y, dtype=np.int32)
        self.feature_names = feature_names
        self.class_names = class_names or {i: f"Class_{i}" for i in np.unique(y)}
        self.fitted = True
        
        print(f"KNN fitted with {len(self.X_train)} training samples")
        print(f"Number of features: {self.X_train.shape[1]}")
        print(f"Classes: {self.class_names}")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels.
        
        Args:
            X: Input features, shape (n_samples, n_features)
            
        Returns:
            Predicted labels, shape (n_samples,)
        """
        if not self.fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")
        
        X = np.array(X, dtype=np.float32)
        predictions = []
        
        for x in X:
            # Calculate distances to all training samples
            distances = [self._calculate_distance(x, x_train) for x_train in self.X_train]
            
            # Get k nearest neighbors
            k_indices = np.argsort(distances)[:self.k]
            k_nearest_labels = self.y_train[k_indices]
            
            # Majority vote
            unique, counts = np.unique(k_nearest_labels, return_counts=True)
            predicted_label = unique[np.argmax(counts)]
            predictions.append(predicted_label)
        
        return np.array(predictions, dtype=np.int32)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities based on neighbor votes.
        
        Args:
            X: Input features, shape (n_samples, n_features)
            
        Returns:
            Class probabilities, shape (n_samples, n_classes)
        """
        if not self.fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")
        
        X = np.array(X, dtype=np.float32)
        n_classes = len(self.class_names)
        probabilities = []
        
        for x in X:
            # Calculate distances to all training samples
            distances = [self._calculate_distance(x, x_train) for x_train in self.X_train]
            
            # Get k nearest neighbors
            k_indices = np.argsort(distances)[:self.k]
            k_nearest_labels = self.y_train[k_indices]
            
            # Calculate probability for each class
            probs = np.zeros(n_classes)
            for label in k_nearest_labels:
                probs[label] += 1
            probs /= self.k
            
            probabilities.append(probs)
        
        return np.array(probabilities, dtype=np.float32)
    
    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        Calculate accuracy score.
        
        Args:
            X: Input features
            y: True labels
            
        Returns:
            Accuracy score
        """
        predictions = self.predict(X)
        return np.mean(predictions == y)
    
    def save(self, path: str):
        """Save the model to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        model_data = {
            'k': self.k,
            'distance_metric': self.distance_metric,
            'X_train': self.X_train,
            'y_train': self.y_train,
            'feature_names': self.feature_names,
            'class_names': self.class_names,
            'fitted': self.fitted
        }
        
        with open(path, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"Model saved to: {path}")
    
    @classmethod
    def load(cls, path: str) -> 'KNNClassifier':
        """Load a model from disk."""
        with open(path, 'rb') as f:
            model_data = pickle.load(f)
        
        model = cls(k=model_data['k'], distance_metric=model_data['distance_metric'])
        model.X_train = model_data['X_train']
        model.y_train = model_data['y_train']
        model.feature_names = model_data['feature_names']
        model.class_names = model_data['class_names']
        model.fitted = model_data['fitted']
        
        print(f"Model loaded from: {path}")
        return model


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, 
                     class_names: Dict[int, str]) -> Dict[str, float]:
    """
    Calculate classification metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: Dictionary mapping class IDs to names
        
    Returns:
        Dictionary of metrics
    """
    n_classes = len(class_names)
    
    # Confusion matrix
    cm = np.zeros((n_classes, n_classes), dtype=np.int32)
    for true, pred in zip(y_true, y_pred):
        cm[true, pred] += 1
    
    # Overall accuracy
    accuracy = np.sum(y_true == y_pred) / len(y_true)
    
    # Per-class metrics
    precision = np.zeros(n_classes)
    recall = np.zeros(n_classes)
    f1 = np.zeros(n_classes)
    
    for i in range(n_classes):
        tp = cm[i, i]
        fp = np.sum(cm[:, i]) - tp
        fn = np.sum(cm[i, :]) - tp
        
        precision[i] = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall[i] = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1[i] = 2 * precision[i] * recall[i] / (precision[i] + recall[i]) if (precision[i] + recall[i]) > 0 else 0
    
    # Macro averages
    macro_precision = np.mean(precision)
    macro_recall = np.mean(recall)
    macro_f1 = np.mean(f1)
    
    metrics = {
        'accuracy': accuracy,
        'macro_precision': macro_precision,
        'macro_recall': macro_recall,
        'macro_f1': macro_f1,
        'confusion_matrix': cm
    }
    
    # Add per-class metrics
    for i, name in class_names.items():
        metrics[f'precision_{name}'] = precision[i]
        metrics[f'recall_{name}'] = recall[i]
        metrics[f'f1_{name}'] = f1[i]
    
    return metrics
