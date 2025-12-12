#!/usr/bin/env python3
"""
visualize_membership.py
Visualize fuzzy membership functions from the configuration file.
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from pathlib import Path
from itertools import combinations
import yaml
import sys


def load_config(config_path):
    """Load the fuzzy configuration file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def get_membership_value(mf_type, params, x):
    """
    Calculate membership value for a given x.
    
    Args:
        mf_type: Type of membership function ('tri', 'trap', 'gauss')
        params: Parameters for the membership function
        x: Input value or array
    
    Returns:
        Membership degree(s)
    """
    x = np.asarray(x, dtype=np.float32)
    
    if mf_type == 'tri':
        # Triangular: [a, b, c]
        a, b, c = params
        left = np.where((a < x) & (x <= b), (x - a) / (b - a + 1e-12), 0.0)
        right = np.where((b < x) & (x < c), (c - x) / (c - b + 1e-12), 0.0)
        peak = np.where(x == b, 1.0, 0.0)
        return left + right + peak
    
    elif mf_type == 'trap':
        # Trapezoidal: [a, b, c, d]
        a, b, c, d = params
        up = np.where((a < x) & (x <= b), (x - a) / (b - a + 1e-12), 0.0)
        plateau = np.where((b < x) & (x <= c), 1.0, 0.0)
        down = np.where((c < x) & (x < d), (d - x) / (d - c + 1e-12), 0.0)
        return up + plateau + down
    
    elif mf_type == 'gauss':
        # Gaussian: [c, sigma]
        c, sigma = params
        return np.exp(-0.5 * ((x - c) / (sigma + 1e-12)) ** 2)
    
    else:
        raise ValueError(f"Unknown membership function type: {mf_type}")


def plot_variable_membership(var_name, var_config, output_path=None):
    """
    Plot membership functions for a single variable.
    
    Args:
        var_name: Name of the fuzzy variable
        var_config: Configuration dictionary for the variable
        output_path: Optional path to save the figure
    """
    feature = var_config['feature']
    sets = var_config['sets']
    
    # Determine x range based on all membership functions
    all_params = []
    for set_name, set_config in sets.items():
        all_params.extend(set_config['params'])
    
    x_min = min(all_params) - 0.1
    x_max = max(all_params) + 0.1
    x = np.linspace(x_min, x_max, 500)
    
    # Create plot
    plt.figure(figsize=(10, 6))
    
    # Plot each membership function
    colors = plt.cm.Set2(np.linspace(0, 1, len(sets)))
    for idx, (set_name, set_config) in enumerate(sets.items()):
        mf_type = set_config['type']
        params = set_config['params']
        
        y = get_membership_value(mf_type, params, x)
        plt.plot(x, y, label=set_name, linewidth=2.5, color=colors[idx])
        plt.fill_between(x, 0, y, alpha=0.2, color=colors[idx])
    
    # Formatting
    plt.xlabel(f'{feature}', fontsize=12, fontweight='bold')
    plt.ylabel('Membership Degree', fontsize=12, fontweight='bold')
    plt.title(f'Membership Functions: {var_name}', fontsize=14, fontweight='bold', pad=15)
    plt.legend(fontsize=11, loc='best')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.ylim(-0.05, 1.05)
    plt.tight_layout()
    
    # Save or show
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {output_path}")
    
    plt.close()


def plot_all_memberships(config, output_dir):
    """
    Plot membership functions for all variables in a grid.
    
    Args:
        config: Full fuzzy configuration dictionary
        output_dir: Directory to save individual plots
    """
    variables = config.get('variables', {})
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create individual plots
    for var_name, var_config in variables.items():
        output_path = output_dir / f'membership_{var_name}.png'
        plot_variable_membership(var_name, var_config, output_path)
    
    # Create combined grid plot
    n_vars = len(variables)
    if n_vars == 0:
        print("No variables found in config!")
        return
    
    fig, axes = plt.subplots(n_vars, 1, figsize=(12, 5 * n_vars))
    if n_vars == 1:
        axes = [axes]
    
    fig.suptitle('Fuzzy Membership Functions', fontsize=16, fontweight='bold', y=0.995)
    
    for idx, (var_name, var_config) in enumerate(variables.items()):
        ax = axes[idx]
        feature = var_config['feature']
        sets = var_config['sets']
        
        # Determine x range
        all_params = []
        for set_name, set_config in sets.items():
            all_params.extend(set_config['params'])
        
        x_min = min(all_params) - 0.1
        x_max = max(all_params) + 0.1
        x = np.linspace(x_min, x_max, 500)
        
        # Plot membership functions
        colors = plt.cm.Set2(np.linspace(0, 1, len(sets)))
        for set_idx, (set_name, set_config) in enumerate(sets.items()):
            mf_type = set_config['type']
            params = set_config['params']
            
            y = get_membership_value(mf_type, params, x)
            ax.plot(x, y, label=set_name, linewidth=2.5, color=colors[set_idx])
            ax.fill_between(x, 0, y, alpha=0.2, color=colors[set_idx])
        
        # Formatting
        ax.set_xlabel(f'{feature}', fontsize=11, fontweight='bold')
        ax.set_ylabel('Membership', fontsize=11, fontweight='bold')
        ax.set_title(f'{var_name}', fontsize=12, fontweight='bold', pad=10)
        ax.legend(fontsize=10, loc='best')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_ylim(-0.05, 1.05)
    
    plt.tight_layout(rect=[0, 0, 1, 0.99])
    
    combined_path = output_dir / 'membership_functions_all.png'
    plt.savefig(combined_path, dpi=300, bbox_inches='tight')
    print(f"Saved combined plot: {combined_path}")
    plt.close()
    
    # Plot output membership functions if available
    if 'output' in config:
        plot_output_memberships(config['output'], output_dir)


def plot_output_memberships(output_config, output_dir):
    """
    Plot output membership functions (class memberships).
    
    Args:
        output_config: Output configuration from fuzzy config
        output_dir: Directory to save the plot
    """
    class_config = output_config.get('class', {})
    sets = class_config.get('sets', {})
    
    if not sets:
        return
    
    # Determine x range
    all_params = []
    for class_name, set_config in sets.items():
        all_params.extend(set_config['params'])
    
    x_min = min(all_params) - 0.2
    x_max = max(all_params) + 0.2
    x = np.linspace(x_min, x_max, 500)
    
    # Create plot
    plt.figure(figsize=(12, 6))
    
    # Plot each class membership
    colors = plt.cm.Set1(np.linspace(0, 1, len(sets)))
    for idx, (class_name, set_config) in enumerate(sets.items()):
        mf_type = set_config['type']
        params = set_config['params']
        
        y = get_membership_value(mf_type, params, x)
        plt.plot(x, y, label=class_name, linewidth=3, color=colors[idx])
        plt.fill_between(x, 0, y, alpha=0.2, color=colors[idx])
    
    # Formatting
    plt.xlabel('Aggregated Activation', fontsize=12, fontweight='bold')
    plt.ylabel('Membership Degree', fontsize=12, fontweight='bold')
    plt.title('Output Class Membership Functions', fontsize=14, fontweight='bold', pad=15)
    plt.legend(fontsize=11, loc='best')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.ylim(-0.05, 1.05)
    plt.tight_layout()
    
    output_path = output_dir / 'membership_output_classes.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved output memberships: {output_path}")
    plt.close()


def plot_3d_surface(config, output_dir):
    """
    Create clean, individual 3D surface plots for each fuzzy set combination.
    
    Args:
        config: Full fuzzy configuration dictionary
        output_dir: Directory to save the plots
    """
    variables = config.get('variables', {})
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if len(variables) < 2:
        print("Need at least 2 variables for 3D surface plots")
        return
    
    # Get all pairs of variables
    var_names = list(variables.keys())
    var_pairs = list(combinations(var_names, 2))
    
    print(f"\nGenerating 3D surface plots for {len(var_pairs)} variable pairs...")
    
    for var1_name, var2_name in var_pairs:
        var1_config = variables[var1_name]
        var2_config = variables[var2_name]
        
        # Create grid for both variables
        all_params_1 = []
        for set_config in var1_config['sets'].values():
            all_params_1.extend(set_config['params'])
        
        all_params_2 = []
        for set_config in var2_config['sets'].values():
            all_params_2.extend(set_config['params'])
        
        x1_min, x1_max = min(all_params_1) - 0.1, max(all_params_1) + 0.1
        x2_min, x2_max = min(all_params_2) - 0.1, max(all_params_2) + 0.1
        
        x1 = np.linspace(x1_min, x1_max, 150)
        x2 = np.linspace(x2_min, x2_max, 150)
        X1, X2 = np.meshgrid(x1, x2)
        
        # Create individual plots for each set combination
        sets1 = var1_config['sets']
        sets2 = var2_config['sets']
        
        for set1_name, set1_config in sets1.items():
            mf1_type = set1_config['type']
            params1 = set1_config['params']
            
            for set2_name, set2_config in sets2.items():
                mf2_type = set2_config['type']
                params2 = set2_config['params']
                
                # Calculate membership degrees for the grid
                Z1 = get_membership_value(mf1_type, params1, X1)
                Z2 = get_membership_value(mf2_type, params2, X2)
                
                # Combined membership using AND operator (minimum)
                Z_combined = np.minimum(Z1, Z2)
                
                # Create individual figure
                fig = plt.figure(figsize=(12, 9))
                ax = fig.add_subplot(111, projection='3d')
                
                # Plot surface with smooth shading
                surf = ax.plot_surface(X1, X2, Z_combined, cmap='viridis', 
                                      alpha=0.95, linewidth=0, antialiased=True,
                                      edgecolor='none', shade=True, 
                                      rstride=1, cstride=1)
                
                # Labels with better formatting
                ax.set_xlabel(var1_config['feature'], fontsize=11, labelpad=12)
                ax.set_ylabel(var2_config['feature'], fontsize=11, labelpad=12)
                ax.set_zlabel('Membership', fontsize=11, labelpad=12)
                ax.set_title(f'{var1_name}.{set1_name} ∩ {var2_name}.{set2_name}', 
                           fontsize=13, fontweight='bold', pad=20)
                
                # Set viewing angle for better perspective
                ax.view_init(elev=30, azim=45)
                
                # Grid styling
                ax.grid(True, alpha=0.3)
                ax.xaxis.pane.fill = False
                ax.yaxis.pane.fill = False
                ax.zaxis.pane.fill = False
                
                # Set z-axis limits
                ax.set_zlim(0, 1.1)
                
                # Add colorbar
                cbar = fig.colorbar(surf, ax=ax, shrink=0.6, aspect=15, pad=0.1)
                cbar.set_label('Membership Degree', rotation=270, labelpad=20, fontsize=10)
                
                plt.tight_layout()
                
                # Save with descriptive filename
                safe_name = f'3d_{var1_name}_{set1_name}_{var2_name}_{set2_name}'.replace(' ', '_')
                output_path = output_dir / f'{safe_name}.png'
                plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
                print(f"Saved: {safe_name}.png")
                plt.close()
    
    # Create combined 3D plot showing all variable interactions
    create_combined_3d_plot(config, output_dir)


def create_combined_3d_plot(config, output_dir):
    """
    Create a single 3D plot showing key membership surfaces.
    
    Args:
        config: Full fuzzy configuration dictionary
        output_dir: Directory to save the plot
    """
    variables = config.get('variables', {})
    var_names = list(variables.keys())
    
    if len(var_names) < 2:
        return
    
    # Take first two variables for the main combined plot
    var1_name, var2_name = var_names[0], var_names[1]
    var1_config = variables[var1_name]
    var2_config = variables[var2_name]
    
    # Create grid
    all_params_1 = []
    for set_config in var1_config['sets'].values():
        all_params_1.extend(set_config['params'])
    
    all_params_2 = []
    for set_config in var2_config['sets'].values():
        all_params_2.extend(set_config['params'])
    
    x1_min, x1_max = min(all_params_1) - 0.1, max(all_params_1) + 0.1
    x2_min, x2_max = min(all_params_2) - 0.1, max(all_params_2) + 0.1
    
    x1 = np.linspace(x1_min, x1_max, 100)
    x2 = np.linspace(x2_min, x2_max, 100)
    X1, X2 = np.meshgrid(x1, x2)
    
    # Get one representative set from each variable
    set1_name = list(var1_config['sets'].keys())[0]
    set2_name = list(var2_config['sets'].keys())[0]
    
    set1_config = var1_config['sets'][set1_name]
    set2_config = var2_config['sets'][set2_name]
    
    # Calculate membership
    Z1 = get_membership_value(set1_config['type'], set1_config['params'], X1)
    Z2 = get_membership_value(set2_config['type'], set2_config['params'], X2)
    Z_combined = np.minimum(Z1, Z2)
    
    # Create plot
    fig = plt.figure(figsize=(14, 10))
    
    # 3D surface plot
    ax1 = fig.add_subplot(2, 2, 1, projection='3d')
    surf1 = ax1.plot_surface(X1, X2, Z1, cmap='Reds', alpha=0.7, linewidth=0)
    ax1.set_xlabel(var1_config['feature'], fontsize=10, labelpad=8)
    ax1.set_ylabel(var2_config['feature'], fontsize=10, labelpad=8)
    ax1.set_zlabel('Membership', fontsize=10, labelpad=8)
    ax1.set_title(f'{var1_name}.{set1_name}', fontsize=11, fontweight='bold')
    ax1.view_init(elev=25, azim=45)
    fig.colorbar(surf1, ax=ax1, shrink=0.5, aspect=5)
    
    ax2 = fig.add_subplot(2, 2, 2, projection='3d')
    surf2 = ax2.plot_surface(X1, X2, Z2, cmap='Blues', alpha=0.7, linewidth=0)
    ax2.set_xlabel(var1_config['feature'], fontsize=10, labelpad=8)
    ax2.set_ylabel(var2_config['feature'], fontsize=10, labelpad=8)
    ax2.set_zlabel('Membership', fontsize=10, labelpad=8)
    ax2.set_title(f'{var2_name}.{set2_name}', fontsize=11, fontweight='bold')
    ax2.view_init(elev=25, azim=45)
    fig.colorbar(surf2, ax=ax2, shrink=0.5, aspect=5)
    
    ax3 = fig.add_subplot(2, 2, 3, projection='3d')
    surf3 = ax3.plot_surface(X1, X2, Z_combined, cmap='viridis', alpha=0.8, linewidth=0)
    ax3.contour(X1, X2, Z_combined, zdir='z', offset=0, cmap='viridis', alpha=0.5)
    ax3.set_xlabel(var1_config['feature'], fontsize=10, labelpad=8)
    ax3.set_ylabel(var2_config['feature'], fontsize=10, labelpad=8)
    ax3.set_zlabel('Membership', fontsize=10, labelpad=8)
    ax3.set_title(f'Combined: {set1_name} ∩ {set2_name}', fontsize=11, fontweight='bold')
    ax3.view_init(elev=25, azim=45)
    fig.colorbar(surf3, ax=ax3, shrink=0.5, aspect=5)
    
    # Contour plot
    ax4 = fig.add_subplot(2, 2, 4)
    contour = ax4.contourf(X1, X2, Z_combined, levels=20, cmap='viridis')
    ax4.set_xlabel(var1_config['feature'], fontsize=10, fontweight='bold')
    ax4.set_ylabel(var2_config['feature'], fontsize=10, fontweight='bold')
    ax4.set_title('Contour Map', fontsize=11, fontweight='bold')
    fig.colorbar(contour, ax=ax4)
    
    plt.suptitle('3D Membership Function Analysis', fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    
    output_path = output_dir / '3d_combined_analysis.png'
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    print(f"Saved combined 3D analysis: {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description='Visualize fuzzy membership functions'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='configs/fuzzy.yaml',
        help='Path to fuzzy configuration file'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='outputs/membership_plots',
        help='Directory to save the plots'
    )
    
    args = parser.parse_args()
    
    # Load config
    if not Path(args.config).exists():
        print(f"Error: Config file not found: {args.config}")
        return
    
    print(f"Loading config from: {args.config}")
    config = load_config(args.config)
    
    # Generate plots
    print(f"Generating membership function plots...")
    plot_all_memberships(config, args.output_dir)
    
    # Generate 3D surface plots
    plot_3d_surface(config, args.output_dir)
    
    print("\nDone! Check the output directory for plots:")
    print(f"  {args.output_dir}")


if __name__ == '__main__':
    main()
