"""
Model evaluation module for Funk-SVD recommender system.
"""
import numpy as np
from typing import Dict
from src.funk_svd import FunkSVD


class ModelEvaluator:
    """
    Evaluator class for computing performance metrics on test data.
    
    This class provides methods to evaluate the Funk-SVD model using
    standard metrics like RMSE and MAE.
    """
    
    def __init__(self, model: FunkSVD):
        """
        Initialize ModelEvaluator with a trained FunkSVD model.
        
        Args:
            model: Trained FunkSVD model instance
        """
        self.model = model
        self.prediction_errors = None
    
    def compute_rmse(self, actual: np.ndarray, predicted: np.ndarray) -> float:
        """
        Compute Root Mean Square Error.
        
        Formula: RMSE = sqrt(mean((actual - predicted)^2))
        
        Args:
            actual: Array of actual ratings
            predicted: Array of predicted ratings
            
        Returns:
            Root Mean Square Error value
        """
        squared_errors = (actual - predicted) ** 2
        rmse = np.sqrt(np.mean(squared_errors))
        return rmse
    
    def compute_mae(self, actual: np.ndarray, predicted: np.ndarray) -> float:
        """
        Compute Mean Absolute Error.
        
        Formula: MAE = mean(abs(actual - predicted))
        
        Args:
            actual: Array of actual ratings
            predicted: Array of predicted ratings
            
        Returns:
            Mean Absolute Error value
        """
        absolute_errors = np.abs(actual - predicted)
        mae = np.mean(absolute_errors)
        return mae
    
    def evaluate(self, test_data: np.ndarray) -> Dict[str, float]:
        """
        Evaluate model on test data and compute RMSE and MAE metrics.
        
        This method computes predictions for the test set, clips them to
        the valid rating range [1, 5], and calculates evaluation metrics.
        
        Args:
            test_data: Test data array with shape (n_samples, 3)
                      where columns are [user_id, item_id, rating]
        
        Returns:
            Dictionary containing 'rmse' and 'mae' metrics
        """
        # Extract user_ids, item_ids, and actual ratings
        user_ids = test_data[:, 0].astype(int)
        item_ids = test_data[:, 1].astype(int)
        actual_ratings = test_data[:, 2]
        
        # Compute predictions for all test samples
        predicted_ratings = self.model.predict_all(user_ids, item_ids)
        
        # Clip predictions to valid rating range [1, 5]
        predicted_ratings = np.clip(predicted_ratings, 1.0, 5.0)
        
        # Store prediction errors for later analysis
        self.prediction_errors = actual_ratings - predicted_ratings
        
        # Calculate RMSE and MAE
        rmse = self.compute_rmse(actual_ratings, predicted_ratings)
        mae = self.compute_mae(actual_ratings, predicted_ratings)
        
        return {
            'rmse': rmse,
            'mae': mae
        }
    
    def get_prediction_errors(self) -> np.ndarray:
        """
        Get the array of prediction errors from the last evaluation.
        
        Returns:
            Array of prediction errors (actual - predicted)
            
        Raises:
            ValueError: If evaluate() has not been called yet
        """
        if self.prediction_errors is None:
            raise ValueError("No prediction errors available. Call evaluate() first.")
        
        return self.prediction_errors
