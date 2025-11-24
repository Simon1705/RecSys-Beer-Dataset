"""
Funk-SVD implementation for collaborative filtering.
"""
import numpy as np
from typing import Tuple


class FunkSVD:
    """
    Funk-SVD model for collaborative filtering using matrix factorization.
    
    This implementation uses stochastic gradient descent to learn latent factors
    for users and items, along with bias terms for improved prediction accuracy.
    """
    
    def __init__(
        self,
        n_factors: int = 50,
        learning_rate: float = 0.005,
        reg_param: float = 0.02,
        n_epochs: int = 20
    ):
        """
        Initialize FunkSVD model with hyperparameters.
        
        Args:
            n_factors: Number of latent factors (k)
            learning_rate: Learning rate for SGD (α)
            reg_param: Regularization parameter (λ)
            n_epochs: Number of training epochs
        """
        self.n_factors = n_factors
        self.learning_rate = learning_rate
        self.reg_param = reg_param
        self.n_epochs = n_epochs
        
        # Model parameters (initialized during fit)
        self.user_factors = None
        self.item_factors = None
        self.user_bias = None
        self.item_bias = None
        self.global_mean = None
        
        self.n_users = None
        self.n_items = None
    
    def _initialize_factors(self, n_users: int, n_items: int) -> None:
        """
        Initialize user and item latent factor matrices with random values.
        
        Args:
            n_users: Number of users
            n_items: Number of items
        """
        self.n_users = n_users
        self.n_items = n_items
        
        # Initialize with uniform random values between 0 and 1
        self.user_factors = np.random.uniform(0, 1, (n_users, self.n_factors))
        self.item_factors = np.random.uniform(0, 1, (n_items, self.n_factors))
    
    def _initialize_biases(self, ratings: np.ndarray) -> None:
        """
        Initialize bias terms and compute global mean rating.
        
        Args:
            ratings: Array of ratings to compute global mean
        """
        # Initialize biases to zero
        self.user_bias = np.zeros(self.n_users)
        self.item_bias = np.zeros(self.n_items)
        
        # Compute global mean rating
        self.global_mean = np.mean(ratings)
    
    def predict(self, user_id: int, item_id: int) -> float:
        """
        Predict rating for a single user-item pair.
        
        Formula: r̂_ui = μ + b_u + b_i + P_u · Q_i^T
        
        Args:
            user_id: User index
            item_id: Item index
            
        Returns:
            Predicted rating
        """
        # Base prediction with global mean and biases
        prediction = self.global_mean + self.user_bias[user_id] + self.item_bias[item_id]
        
        # Add dot product of latent factors
        prediction += np.dot(self.user_factors[user_id], self.item_factors[item_id])
        
        return prediction
    
    def predict_all(self, user_ids: np.ndarray, item_ids: np.ndarray) -> np.ndarray:
        """
        Predict ratings for multiple user-item pairs using vectorized operations.
        
        Args:
            user_ids: Array of user indices
            item_ids: Array of item indices
            
        Returns:
            Array of predicted ratings
        """
        # Vectorized computation
        predictions = (
            self.global_mean +
            self.user_bias[user_ids] +
            self.item_bias[item_ids] +
            np.sum(self.user_factors[user_ids] * self.item_factors[item_ids], axis=1)
        )
        
        return predictions
    
    def get_user_factors(self) -> np.ndarray:
        """
        Get the user latent factor matrix.
        
        Returns:
            User factor matrix (n_users × n_factors)
        """
        return self.user_factors
    
    def get_item_factors(self) -> np.ndarray:
        """
        Get the item latent factor matrix.
        
        Returns:
            Item factor matrix (n_items × n_factors)
        """
        return self.item_factors
    
    def fit(self, train_data: np.ndarray, verbose: bool = True) -> None:
        """
        Train the model using stochastic gradient descent.
        
        Args:
            train_data: Training data array with shape (n_samples, 3)
                       where columns are [user_id, item_id, rating]
            verbose: If True, print training progress
        """
        # Extract user_ids, item_ids, and ratings
        user_ids = train_data[:, 0].astype(int)
        item_ids = train_data[:, 1].astype(int)
        ratings = train_data[:, 2]
        
        # Determine number of unique users and items
        n_users = int(np.max(user_ids)) + 1
        n_items = int(np.max(item_ids)) + 1
        
        # Initialize model parameters
        self._initialize_factors(n_users, n_items)
        self._initialize_biases(ratings)
        
        # Training loop - iterate for n_epochs
        for epoch in range(self.n_epochs):
            # Iterate through all training samples
            for idx in range(len(train_data)):
                user_id = user_ids[idx]
                item_id = item_ids[idx]
                actual_rating = ratings[idx]
                
                # Compute prediction
                predicted_rating = self.predict(user_id, item_id)
                
                # Compute prediction error
                error = actual_rating - predicted_rating
                
                # Update user and item latent factors using SGD with regularization
                # Store current values for simultaneous update
                user_factor_old = self.user_factors[user_id].copy()
                item_factor_old = self.item_factors[item_id].copy()
                
                # Update user factors: P_u ← P_u + α(e_ui · Q_i - λ · P_u)
                self.user_factors[user_id] += self.learning_rate * (
                    error * item_factor_old - self.reg_param * user_factor_old
                )
                
                # Update item factors: Q_i ← Q_i + α(e_ui · P_u - λ · Q_i)
                self.item_factors[item_id] += self.learning_rate * (
                    error * user_factor_old - self.reg_param * item_factor_old
                )
                
                # Update user bias: b_u ← b_u + α(e_ui - λ · b_u)
                self.user_bias[user_id] += self.learning_rate * (
                    error - self.reg_param * self.user_bias[user_id]
                )
                
                # Update item bias: b_i ← b_i + α(e_ui - λ · b_i)
                self.item_bias[item_id] += self.learning_rate * (
                    error - self.reg_param * self.item_bias[item_id]
                )
            
            # Compute and display training RMSE after each epoch
            if verbose:
                train_rmse = self._compute_training_rmse(train_data)
                print(f"Epoch {epoch + 1}/{self.n_epochs} - Training RMSE: {train_rmse:.4f}")
    
    def _compute_training_rmse(self, train_data: np.ndarray) -> float:
        """
        Compute RMSE on training data.
        
        Args:
            train_data: Training data array with shape (n_samples, 3)
                       where columns are [user_id, item_id, rating]
        
        Returns:
            Root Mean Square Error
        """
        user_ids = train_data[:, 0].astype(int)
        item_ids = train_data[:, 1].astype(int)
        actual_ratings = train_data[:, 2]
        
        # Compute predictions for all training samples
        predicted_ratings = self.predict_all(user_ids, item_ids)
        
        # Compute RMSE
        squared_errors = (actual_ratings - predicted_ratings) ** 2
        rmse = np.sqrt(np.mean(squared_errors))
        
        return rmse
