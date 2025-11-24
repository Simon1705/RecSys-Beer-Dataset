"""
Visualizer class untuk generate visualisasi training dan evaluation results.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional


class Visualizer:
    """Class untuk generate visualisasi hasil training dan evaluasi model."""
    
    @staticmethod
    def plot_training_curve(history: Dict[str, List[float]], save_path: Optional[str] = None) -> None:
        """
        Plot training curve showing RMSE vs epochs.
        
        Args:
            history: Dictionary containing training history with 'rmse' key
            save_path: Optional path to save the plot as PNG file
        """
        if 'rmse' not in history or len(history['rmse']) == 0:
            raise ValueError("History must contain 'rmse' key with non-empty list")
        
        rmse_values = history['rmse']
        epochs = list(range(1, len(rmse_values) + 1))
        
        plt.figure(figsize=(10, 6))
        plt.plot(epochs, rmse_values, marker='o', linewidth=2, markersize=6, color='#2E86AB')
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('RMSE', fontsize=12)
        plt.title('Training Curve: RMSE vs Epochs', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        
        # Add summary statistics as text
        final_rmse = rmse_values[-1]
        min_rmse = min(rmse_values)
        min_epoch = rmse_values.index(min_rmse) + 1
        
        stats_text = f'Final RMSE: {final_rmse:.4f}\nMin RMSE: {min_rmse:.4f} (Epoch {min_epoch})'
        plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes,
                fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Training curve saved to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    @staticmethod
    def plot_error_distribution(errors: np.ndarray, save_path: Optional[str] = None) -> None:
        """
        Plot histogram of prediction errors.
        
        Args:
            errors: Array of prediction errors (actual - predicted)
            save_path: Optional path to save the plot as PNG file
        """
        if len(errors) == 0:
            raise ValueError("Errors array cannot be empty")
        
        plt.figure(figsize=(10, 6))
        
        # Create histogram
        n, bins, patches = plt.hist(errors, bins=50, color='#A23B72', alpha=0.7, edgecolor='black')
        
        plt.xlabel('Prediction Error (Actual - Predicted)', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.title('Distribution of Prediction Errors', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3, axis='y')
        
        # Add vertical line at zero
        plt.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Error')
        
        # Calculate and display summary statistics
        mean_error = np.mean(errors)
        std_error = np.std(errors)
        q25 = np.percentile(errors, 25)
        q50 = np.percentile(errors, 50)
        q75 = np.percentile(errors, 75)
        
        stats_text = (f'Mean: {mean_error:.4f}\n'
                     f'Std: {std_error:.4f}\n'
                     f'Q1: {q25:.4f}\n'
                     f'Median: {q50:.4f}\n'
                     f'Q3: {q75:.4f}')
        
        plt.text(0.98, 0.98, stats_text, transform=plt.gca().transAxes,
                fontsize=10, verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
        
        plt.legend()
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Error distribution plot saved to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    @staticmethod
    def plot_rating_distribution(actual_ratings: np.ndarray, predicted_ratings: np.ndarray,
                                 save_path: Optional[str] = None) -> None:
        """
        Plot comparison of original vs predicted rating distributions.
        
        Args:
            actual_ratings: Array of actual ratings
            predicted_ratings: Array of predicted ratings
            save_path: Optional path to save the plot as PNG file
        """
        if len(actual_ratings) == 0 or len(predicted_ratings) == 0:
            raise ValueError("Rating arrays cannot be empty")
        
        if len(actual_ratings) != len(predicted_ratings):
            raise ValueError("Actual and predicted ratings must have the same length")
        
        plt.figure(figsize=(12, 6))
        
        # Create side-by-side histograms
        bins = np.arange(0.5, 6, 0.5)
        
        plt.hist(actual_ratings, bins=bins, alpha=0.6, label='Actual Ratings',
                color='#06A77D', edgecolor='black')
        plt.hist(predicted_ratings, bins=bins, alpha=0.6, label='Predicted Ratings',
                color='#F18F01', edgecolor='black')
        
        plt.xlabel('Rating', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.title('Distribution Comparison: Actual vs Predicted Ratings', fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3, axis='y')
        
        # Calculate and display summary statistics for both
        actual_mean = np.mean(actual_ratings)
        actual_std = np.std(actual_ratings)
        pred_mean = np.mean(predicted_ratings)
        pred_std = np.std(predicted_ratings)
        
        stats_text = (f'Actual - Mean: {actual_mean:.4f}, Std: {actual_std:.4f}\n'
                     f'Predicted - Mean: {pred_mean:.4f}, Std: {pred_std:.4f}')
        
        plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes,
                fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.5))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Rating distribution plot saved to {save_path}")
        else:
            plt.show()
        
        plt.close()
