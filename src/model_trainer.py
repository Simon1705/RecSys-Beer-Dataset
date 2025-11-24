"""
ModelTrainer class for orchestrating FunkSVD model training with history tracking.
"""
import numpy as np
import pandas as pd
from typing import Dict, List
from src.funk_svd import FunkSVD


class ModelTrainer:
    """
    Orchestrates the training process for FunkSVD model with progress monitoring
    and history tracking.
    """
    
    def __init__(self, model: FunkSVD):
        """
        Initialize ModelTrainer with a FunkSVD model instance.
        
        Args:
            model: FunkSVD model instance to train
        """
        self.model = model
        self.training_history = {
            'epoch': [],
            'rmse': []
        }
    
    def train(self, train_data: pd.DataFrame, verbose: bool = True) -> Dict[str, List]:
        """
        Execute training process with progress monitoring and history tracking.
        
        This method orchestrates the training by calling model.fit() and captures
        the training RMSE for each epoch to build a training history.
        
        Args:
            train_data: Training data DataFrame with columns [user_id, item_id, rating]
            verbose: If True, display training progress
            
        Returns:
            Dictionary containing training history with 'epoch' and 'rmse' keys
        """
        # Reset training history
        self.training_history = {
            'epoch': [],
            'rmse': []
        }
        
        # Convert DataFrame to numpy array for model training
        if isinstance(train_data, pd.DataFrame):
            train_array = train_data[['user_id', 'item_id', 'rating']].values
        else:
            train_array = train_data
        
        # Extract training parameters
        n_epochs = self.model.n_epochs
        
        # Perform initial setup (same as fit method)
        user_ids = train_array[:, 0].astype(int)
        item_ids = train_array[:, 1].astype(int)
        ratings = train_array[:, 2]
        
        n_users = int(np.max(user_ids)) + 1
        n_items = int(np.max(item_ids)) + 1
        
        # Initialize model parameters
        self.model._initialize_factors(n_users, n_items)
        self.model._initialize_biases(ratings)
        
        # Training loop with history tracking
        for epoch in range(n_epochs):
            # Iterate through all training samples
            for idx in range(len(train_array)):
                user_id = user_ids[idx]
                item_id = item_ids[idx]
                actual_rating = ratings[idx]
                
                # Compute prediction
                predicted_rating = self.model.predict(user_id, item_id)
                
                # Compute prediction error
                error = actual_rating - predicted_rating
                
                # Update parameters using SGD
                user_factor_old = self.model.user_factors[user_id].copy()
                item_factor_old = self.model.item_factors[item_id].copy()
                
                self.model.user_factors[user_id] += self.model.learning_rate * (
                    error * item_factor_old - self.model.reg_param * user_factor_old
                )
                
                self.model.item_factors[item_id] += self.model.learning_rate * (
                    error * user_factor_old - self.model.reg_param * item_factor_old
                )
                
                self.model.user_bias[user_id] += self.model.learning_rate * (
                    error - self.model.reg_param * self.model.user_bias[user_id]
                )
                
                self.model.item_bias[item_id] += self.model.learning_rate * (
                    error - self.model.reg_param * self.model.item_bias[item_id]
                )
            
            # Compute training RMSE for this epoch
            train_rmse = self.model._compute_training_rmse(train_array)
            
            # Track history
            self.training_history['epoch'].append(epoch + 1)
            self.training_history['rmse'].append(train_rmse)
            
            # Display progress if verbose
            if verbose:
                print(f"Epoch {epoch + 1}/{n_epochs} - Training RMSE: {train_rmse:.4f}")
        
        return self.training_history
    
    def get_training_history(self) -> Dict[str, List]:
        """
        Get the training history containing RMSE per epoch.
        
        Returns:
            Dictionary with 'epoch' and 'rmse' lists tracking training progress
        """
        return self.training_history
