"""
Unit tests for ModelPersistence class.
"""

import pytest
import numpy as np
import tempfile
import os
from src.funk_svd import FunkSVD
from src.model_persistence import ModelPersistence


class TestModelPersistence:
    """Test suite for ModelPersistence class."""
    
    def setup_method(self):
        """Set up test fixtures before each test method."""
        # Create a trained model
        train_data = np.array([
            [0, 0, 5.0],
            [0, 1, 4.0],
            [1, 0, 4.0],
            [1, 1, 3.0],
            [2, 0, 3.0],
            [2, 1, 2.0],
        ])
        
        self.model = FunkSVD(n_factors=3, learning_rate=0.01, reg_param=0.02, n_epochs=5)
        self.model.fit(train_data, verbose=False)
        
        # Create mappings
        self.user_mapping = {'user1': 0, 'user2': 1, 'user3': 2}
        self.item_mapping = {'beer1': 0, 'beer2': 1}
    
    def test_save_model_success(self):
        """Test successful model saving."""
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, 'test_model.pkl')
            
            # Save model
            ModelPersistence.save_model(self.model, filepath)
            
            # Check file was created
            assert os.path.exists(filepath)
            assert os.path.getsize(filepath) > 0
    
    def test_save_model_with_metadata(self):
        """Test saving model with custom metadata."""
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, 'test_model.pkl')
            
            metadata = {
                'dataset': 'beer_reviews',
                'train_rmse': 0.5,
                'test_rmse': 0.6
            }
            
            # Save model with metadata
            ModelPersistence.save_model(self.model, filepath, metadata=metadata)
            
            # Load and verify metadata is preserved
            loaded_model, loaded_metadata = ModelPersistence.load_model(filepath)
            
            assert 'custom_metadata' in loaded_metadata
            assert loaded_metadata['custom_metadata']['dataset'] == 'beer_reviews'
            assert loaded_metadata['custom_metadata']['train_rmse'] == 0.5
    
    def test_save_untrained_model_error(self):
        """Test that saving untrained model raises error."""
        untrained_model = FunkSVD()
        
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, 'test_model.pkl')
            
            with pytest.raises(ValueError, match="Cannot save untrained model"):
                ModelPersistence.save_model(untrained_model, filepath)
    
    def test_load_model_success(self):
        """Test successful model loading."""
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, 'test_model.pkl')
            
            # Save model
            ModelPersistence.save_model(self.model, filepath)
            
            # Load model
            loaded_model, metadata = ModelPersistence.load_model(filepath)
            
            # Verify model parameters are restored
            assert loaded_model.n_factors == self.model.n_factors
            assert loaded_model.learning_rate == self.model.learning_rate
            assert loaded_model.reg_param == self.model.reg_param
            assert loaded_model.n_epochs == self.model.n_epochs
            assert loaded_model.n_users == self.model.n_users
            assert loaded_model.n_items == self.model.n_items
            
            # Verify matrices are identical
            assert np.array_equal(loaded_model.user_factors, self.model.user_factors)
            assert np.array_equal(loaded_model.item_factors, self.model.item_factors)
            assert np.array_equal(loaded_model.user_bias, self.model.user_bias)
            assert np.array_equal(loaded_model.item_bias, self.model.item_bias)
            assert loaded_model.global_mean == self.model.global_mean
    
    def test_load_model_predictions_identical(self):
        """Test that loaded model produces identical predictions."""
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, 'test_model.pkl')
            
            # Save model
            ModelPersistence.save_model(self.model, filepath)
            
            # Make predictions with original model
            test_data = np.array([[0, 0], [1, 1], [2, 0]])
            original_predictions = self.model.predict_all(test_data[:, 0], test_data[:, 1])
            
            # Load model
            loaded_model, _ = ModelPersistence.load_model(filepath)
            
            # Make predictions with loaded model
            loaded_predictions = loaded_model.predict_all(test_data[:, 0], test_data[:, 1])
            
            # Predictions should be identical
            assert np.allclose(original_predictions, loaded_predictions, atol=1e-10)
    
    def test_load_nonexistent_file(self):
        """Test loading from nonexistent file raises error."""
        with pytest.raises(FileNotFoundError):
            ModelPersistence.load_model('nonexistent_model.pkl')
    
    def test_save_mappings_success(self):
        """Test successful mappings saving."""
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, 'test_mappings.pkl')
            
            # Save mappings
            ModelPersistence.save_mappings(
                self.user_mapping,
                self.item_mapping,
                filepath
            )
            
            # Check file was created
            assert os.path.exists(filepath)
            assert os.path.getsize(filepath) > 0
    
    def test_load_mappings_success(self):
        """Test successful mappings loading."""
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, 'test_mappings.pkl')
            
            # Save mappings
            ModelPersistence.save_mappings(
                self.user_mapping,
                self.item_mapping,
                filepath
            )
            
            # Load mappings
            loaded_user_mapping, loaded_item_mapping = ModelPersistence.load_mappings(filepath)
            
            # Verify mappings are identical
            assert loaded_user_mapping == self.user_mapping
            assert loaded_item_mapping == self.item_mapping
    
    def test_load_mappings_nonexistent_file(self):
        """Test loading mappings from nonexistent file raises error."""
        with pytest.raises(FileNotFoundError):
            ModelPersistence.load_mappings('nonexistent_mappings.pkl')
    
    def test_validate_dimensions(self):
        """Test dimension validation during model loading."""
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, 'test_model.pkl')
            
            # Save valid model
            ModelPersistence.save_model(self.model, filepath)
            
            # Load and corrupt the model data
            import pickle
            with open(filepath, 'rb') as f:
                model_data = pickle.load(f)
            
            # Corrupt user_factors dimensions
            model_data['user_factors'] = np.random.rand(999, 3)  # Wrong n_users
            
            # Save corrupted data
            with open(filepath, 'wb') as f:
                pickle.dump(model_data, f)
            
            # Loading should raise IOError (ValueError is caught and re-raised as IOError)
            with pytest.raises(IOError, match="Invalid user_factors shape"):
                ModelPersistence.load_model(filepath)
    
    def test_save_load_roundtrip(self):
        """Test complete save-load roundtrip preserves all data."""
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, 'model.pkl')
            mappings_path = os.path.join(tmpdir, 'mappings.pkl')
            
            # Save model and mappings
            metadata = {'test_info': 'roundtrip_test'}
            ModelPersistence.save_model(self.model, model_path, metadata=metadata)
            ModelPersistence.save_mappings(
                self.user_mapping,
                self.item_mapping,
                mappings_path
            )
            
            # Load model and mappings
            loaded_model, loaded_metadata = ModelPersistence.load_model(model_path)
            loaded_user_mapping, loaded_item_mapping = ModelPersistence.load_mappings(mappings_path)
            
            # Verify everything matches
            assert loaded_model.n_factors == self.model.n_factors
            assert loaded_user_mapping == self.user_mapping
            assert loaded_item_mapping == self.item_mapping
            assert loaded_metadata['custom_metadata']['test_info'] == 'roundtrip_test'
            
            # Verify predictions are identical
            test_users = np.array([0, 1, 2])
            test_items = np.array([0, 1, 0])
            
            original_preds = self.model.predict_all(test_users, test_items)
            loaded_preds = loaded_model.predict_all(test_users, test_items)
            
            assert np.allclose(original_preds, loaded_preds, atol=1e-10)
    
    def test_metadata_timestamp(self):
        """Test that save timestamp is recorded in metadata."""
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, 'test_model.pkl')
            
            # Save model
            ModelPersistence.save_model(self.model, filepath)
            
            # Load and check timestamp
            _, metadata = ModelPersistence.load_model(filepath)
            
            assert 'save_timestamp' in metadata
            assert isinstance(metadata['save_timestamp'], str)
            assert len(metadata['save_timestamp']) > 0
