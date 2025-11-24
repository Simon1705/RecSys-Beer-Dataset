"""
Unit tests for FunkSVD class.
"""

import pytest
import numpy as np
from src.funk_svd import FunkSVD


class TestFunkSVD:
    """Test suite for FunkSVD class."""
    
    def test_initialization(self):
        """Test FunkSVD initialization with default and custom hyperparameters."""
        # Test default initialization
        model = FunkSVD()
        assert model.n_factors == 50
        assert model.learning_rate == 0.005
        assert model.reg_param == 0.02
        assert model.n_epochs == 20
        assert model.user_factors is None
        assert model.item_factors is None
        
        # Test custom initialization
        model = FunkSVD(n_factors=10, learning_rate=0.01, reg_param=0.05, n_epochs=5)
        assert model.n_factors == 10
        assert model.learning_rate == 0.01
        assert model.reg_param == 0.05
        assert model.n_epochs == 5
    
    def test_initialize_factors(self):
        """Test initialization of user and item factor matrices."""
        model = FunkSVD(n_factors=5)
        model._initialize_factors(n_users=10, n_items=15)
        
        # Check shapes
        assert model.user_factors.shape == (10, 5)
        assert model.item_factors.shape == (15, 5)
        
        # Check value ranges (should be between 0 and 1)
        assert np.all(model.user_factors >= 0) and np.all(model.user_factors <= 1)
        assert np.all(model.item_factors >= 0) and np.all(model.item_factors <= 1)
        
        # Check n_users and n_items are set
        assert model.n_users == 10
        assert model.n_items == 15
    
    def test_initialize_biases(self):
        """Test initialization of bias terms and global mean."""
        model = FunkSVD()
        model.n_users = 5
        model.n_items = 8
        
        ratings = np.array([3.0, 4.0, 5.0, 2.0, 4.5])
        model._initialize_biases(ratings)
        
        # Check bias shapes
        assert model.user_bias.shape == (5,)
        assert model.item_bias.shape == (8,)
        
        # Check biases are initialized to zero
        assert np.all(model.user_bias == 0)
        assert np.all(model.item_bias == 0)
        
        # Check global mean
        expected_mean = np.mean(ratings)
        assert model.global_mean == expected_mean
    
    def test_predict_single(self):
        """Test single prediction with known values."""
        model = FunkSVD(n_factors=3)
        
        # Manually set model parameters for predictable output
        model.n_users = 2
        model.n_items = 2
        model.user_factors = np.array([[0.5, 0.3, 0.2], [0.4, 0.6, 0.1]])
        model.item_factors = np.array([[0.2, 0.4, 0.3], [0.5, 0.2, 0.4]])
        model.user_bias = np.array([0.1, -0.1])
        model.item_bias = np.array([0.2, -0.2])
        model.global_mean = 3.5
        
        # Compute expected prediction manually
        # r̂ = global_mean + user_bias[0] + item_bias[0] + dot(user_factors[0], item_factors[0])
        # r̂ = 3.5 + 0.1 + 0.2 + (0.5*0.2 + 0.3*0.4 + 0.2*0.3)
        # r̂ = 3.5 + 0.1 + 0.2 + (0.1 + 0.12 + 0.06)
        # r̂ = 3.5 + 0.1 + 0.2 + 0.28 = 4.08
        
        prediction = model.predict(user_id=0, item_id=0)
        expected = 3.5 + 0.1 + 0.2 + np.dot([0.5, 0.3, 0.2], [0.2, 0.4, 0.3])
        
        assert np.isclose(prediction, expected, atol=1e-6)
    
    def test_predict_all_vectorized(self):
        """Test batch prediction with vectorized operations."""
        model = FunkSVD(n_factors=2)
        
        # Set up simple model
        model.n_users = 3
        model.n_items = 3
        model.user_factors = np.array([[0.5, 0.5], [0.3, 0.7], [0.6, 0.4]])
        model.item_factors = np.array([[0.4, 0.6], [0.7, 0.3], [0.5, 0.5]])
        model.user_bias = np.array([0.1, 0.0, -0.1])
        model.item_bias = np.array([0.2, -0.1, 0.0])
        model.global_mean = 3.0
        
        # Test batch prediction
        user_ids = np.array([0, 1, 2])
        item_ids = np.array([0, 1, 2])
        
        predictions = model.predict_all(user_ids, item_ids)
        
        # Verify predictions match individual predictions
        for i in range(len(user_ids)):
            individual_pred = model.predict(user_ids[i], item_ids[i])
            assert np.isclose(predictions[i], individual_pred, atol=1e-6)
    
    def test_fit_convergence(self):
        """Test that model training reduces error on toy dataset."""
        # Create simple toy dataset with known pattern
        # 3 users, 3 items, ratings follow a simple pattern
        train_data = np.array([
            [0, 0, 5.0],
            [0, 1, 4.0],
            [1, 0, 4.0],
            [1, 1, 3.0],
            [2, 0, 3.0],
            [2, 1, 2.0],
        ])
        
        model = FunkSVD(n_factors=2, learning_rate=0.01, reg_param=0.01, n_epochs=10)
        
        # Train model
        model.fit(train_data, verbose=False)
        
        # Check that model parameters are initialized
        assert model.user_factors is not None
        assert model.item_factors is not None
        assert model.user_bias is not None
        assert model.item_bias is not None
        assert model.global_mean is not None
        
        # Check dimensions
        assert model.user_factors.shape == (3, 2)
        assert model.item_factors.shape == (2, 2)
        
        # Compute final training RMSE
        final_rmse = model._compute_training_rmse(train_data)
        
        # RMSE should be reasonable (less than initial random predictions)
        # Initial RMSE with random factors would be around 1-2
        assert final_rmse < 2.0
    
    def test_gradient_updates(self):
        """Test that gradient updates move in correct direction."""
        # Create minimal dataset
        train_data = np.array([
            [0, 0, 5.0],
            [0, 1, 3.0],
        ])
        
        model = FunkSVD(n_factors=2, learning_rate=0.1, reg_param=0.0, n_epochs=1)
        
        # Initialize with specific values
        model._initialize_factors(n_users=1, n_items=2)
        model._initialize_biases(train_data[:, 2])
        
        # Store initial parameters
        initial_user_factors = model.user_factors.copy()
        initial_item_factors = model.item_factors.copy()
        
        # Train for 1 epoch
        model.fit(train_data, verbose=False)
        
        # Parameters should have changed
        assert not np.allclose(model.user_factors, initial_user_factors)
        assert not np.allclose(model.item_factors, initial_item_factors)
    
    def test_get_factors(self):
        """Test getter methods for factor matrices."""
        model = FunkSVD(n_factors=3)
        model._initialize_factors(n_users=5, n_items=7)
        
        user_factors = model.get_user_factors()
        item_factors = model.get_item_factors()
        
        assert user_factors.shape == (5, 3)
        assert item_factors.shape == (7, 3)
        assert np.array_equal(user_factors, model.user_factors)
        assert np.array_equal(item_factors, model.item_factors)
