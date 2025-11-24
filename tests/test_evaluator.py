"""
Unit tests for ModelEvaluator class.
"""

import pytest
import numpy as np
from src.funk_svd import FunkSVD
from src.model_evaluator import ModelEvaluator


class TestModelEvaluator:
    """Test suite for ModelEvaluator class."""
    
    def test_compute_rmse_known_values(self):
        """Test RMSE calculation with known values."""
        # Create a dummy model (not used for RMSE calculation)
        model = FunkSVD()
        evaluator = ModelEvaluator(model)
        
        # Test case 1: Perfect predictions
        actual = np.array([3.0, 4.0, 5.0, 2.0])
        predicted = np.array([3.0, 4.0, 5.0, 2.0])
        rmse = evaluator.compute_rmse(actual, predicted)
        assert rmse == 0.0
        
        # Test case 2: Known RMSE
        # Errors: [1, -1, 0, 0]
        # Squared errors: [1, 1, 0, 0]
        # Mean: 0.5
        # RMSE: sqrt(0.5) ≈ 0.7071
        actual = np.array([3.0, 4.0, 5.0, 2.0])
        predicted = np.array([2.0, 5.0, 5.0, 2.0])
        rmse = evaluator.compute_rmse(actual, predicted)
        expected_rmse = np.sqrt(0.5)
        assert np.isclose(rmse, expected_rmse, atol=1e-6)
        
        # Test case 3: Another known case
        # Errors: [1, 2, 3]
        # Squared errors: [1, 4, 9]
        # Mean: 14/3
        # RMSE: sqrt(14/3) ≈ 2.1602
        actual = np.array([5.0, 5.0, 5.0])
        predicted = np.array([4.0, 3.0, 2.0])
        rmse = evaluator.compute_rmse(actual, predicted)
        expected_rmse = np.sqrt(14.0 / 3.0)
        assert np.isclose(rmse, expected_rmse, atol=1e-4)
    
    def test_compute_mae_known_values(self):
        """Test MAE calculation with known values."""
        model = FunkSVD()
        evaluator = ModelEvaluator(model)
        
        # Test case 1: Perfect predictions
        actual = np.array([3.0, 4.0, 5.0, 2.0])
        predicted = np.array([3.0, 4.0, 5.0, 2.0])
        mae = evaluator.compute_mae(actual, predicted)
        assert mae == 0.0
        
        # Test case 2: Known MAE
        # Absolute errors: [1, 1, 0, 0]
        # Mean: 0.5
        actual = np.array([3.0, 4.0, 5.0, 2.0])
        predicted = np.array([2.0, 5.0, 5.0, 2.0])
        mae = evaluator.compute_mae(actual, predicted)
        assert mae == 0.5
        
        # Test case 3: Another known case
        # Absolute errors: [1, 2, 3]
        # Mean: 2.0
        actual = np.array([5.0, 5.0, 5.0])
        predicted = np.array([4.0, 3.0, 2.0])
        mae = evaluator.compute_mae(actual, predicted)
        assert mae == 2.0
    
    def test_evaluate_with_trained_model(self):
        """Test evaluate method with a trained model."""
        # Create and train a simple model
        train_data = np.array([
            [0, 0, 5.0],
            [0, 1, 4.0],
            [1, 0, 4.0],
            [1, 1, 3.0],
        ])
        
        model = FunkSVD(n_factors=2, learning_rate=0.01, reg_param=0.01, n_epochs=5)
        model.fit(train_data, verbose=False)
        
        # Create test data
        test_data = np.array([
            [0, 0, 5.0],
            [1, 1, 3.0],
        ])
        
        evaluator = ModelEvaluator(model)
        metrics = evaluator.evaluate(test_data)
        
        # Check that metrics dictionary has correct keys
        assert 'rmse' in metrics
        assert 'mae' in metrics
        
        # Check that metrics are positive numbers
        assert metrics['rmse'] > 0
        assert metrics['mae'] > 0
        
        # RMSE should be >= MAE (mathematical property)
        assert metrics['rmse'] >= metrics['mae']
    
    def test_evaluate_clipping(self):
        """Test that predictions are clipped to [1, 5] range."""
        # Create a model with extreme predictions
        model = FunkSVD(n_factors=2)
        model.n_users = 2
        model.n_items = 2
        
        # Set parameters to produce out-of-range predictions
        model.user_factors = np.array([[10.0, 10.0], [0.1, 0.1]])
        model.item_factors = np.array([[10.0, 10.0], [0.1, 0.1]])
        model.user_bias = np.array([5.0, -5.0])
        model.item_bias = np.array([5.0, -5.0])
        model.global_mean = 3.0
        
        # Test data
        test_data = np.array([
            [0, 0, 5.0],  # Will predict very high
            [1, 1, 1.0],  # Will predict very low
        ])
        
        evaluator = ModelEvaluator(model)
        metrics = evaluator.evaluate(test_data)
        
        # Predictions should be clipped, so errors should be reasonable
        # Without clipping, errors would be huge
        assert metrics['rmse'] < 10.0  # Should be much smaller with clipping
        assert metrics['mae'] < 10.0
    
    def test_get_prediction_errors(self):
        """Test getting prediction errors after evaluation."""
        # Create simple model
        train_data = np.array([
            [0, 0, 5.0],
            [0, 1, 3.0],
        ])
        
        model = FunkSVD(n_factors=2, learning_rate=0.01, reg_param=0.01, n_epochs=3)
        model.fit(train_data, verbose=False)
        
        test_data = np.array([
            [0, 0, 5.0],
            [0, 1, 3.0],
        ])
        
        evaluator = ModelEvaluator(model)
        
        # Should raise error before evaluation
        with pytest.raises(ValueError, match="No prediction errors available"):
            evaluator.get_prediction_errors()
        
        # Evaluate first
        evaluator.evaluate(test_data)
        
        # Now should return errors
        errors = evaluator.get_prediction_errors()
        assert len(errors) == 2
        assert isinstance(errors, np.ndarray)
    
    def test_evaluate_empty_test_set(self):
        """Test evaluation with empty test set."""
        model = FunkSVD(n_factors=2)
        model.n_users = 2
        model.n_items = 2
        model.user_factors = np.random.rand(2, 2)
        model.item_factors = np.random.rand(2, 2)
        model.user_bias = np.zeros(2)
        model.item_bias = np.zeros(2)
        model.global_mean = 3.0
        
        evaluator = ModelEvaluator(model)
        
        # Empty test data
        test_data = np.array([]).reshape(0, 3)
        
        # Should handle gracefully (will produce NaN or raise warning)
        # This tests robustness
        try:
            metrics = evaluator.evaluate(test_data)
            # If it doesn't raise, check for NaN
            assert np.isnan(metrics['rmse']) or metrics['rmse'] >= 0
        except (ValueError, RuntimeWarning):
            # Expected behavior for empty data
            pass
