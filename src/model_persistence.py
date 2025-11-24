"""
Model persistence utilities for saving and loading trained FunkSVD models.
"""
import pickle
import os
from typing import Dict, Tuple, Any
from datetime import datetime
import numpy as np


class ModelPersistence:
    """
    Static utility class for saving and loading FunkSVD models and mappings.
    """
    
    @staticmethod
    def save_model(model, filepath: str, metadata: Dict = None) -> None:
        """
        Serialize and save a trained FunkSVD model to disk.
        
        Args:
            model: Trained FunkSVD model instance
            filepath: Path where the model will be saved
            metadata: Optional dictionary with additional metadata
                     (e.g., dataset info, training time, performance metrics)
        
        Raises:
            ValueError: If model is not trained (parameters are None)
            IOError: If save operation fails
        """
        # Validate that model is trained
        if model.user_factors is None or model.item_factors is None:
            raise ValueError("Cannot save untrained model. Model parameters are None.")
        
        # Prepare model data dictionary
        model_data = {
            # Model parameters
            'user_factors': model.user_factors,
            'item_factors': model.item_factors,
            'user_bias': model.user_bias,
            'item_bias': model.item_bias,
            'global_mean': model.global_mean,
            
            # Hyperparameters
            'n_factors': model.n_factors,
            'learning_rate': model.learning_rate,
            'reg_param': model.reg_param,
            'n_epochs': model.n_epochs,
            
            # Dimensions
            'n_users': model.n_users,
            'n_items': model.n_items,
            
            # Metadata
            'save_timestamp': datetime.now().isoformat(),
            'metadata': metadata if metadata is not None else {}
        }
        
        try:
            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            
            # Save using pickle
            with open(filepath, 'wb') as f:
                pickle.dump(model_data, f, protocol=pickle.HIGHEST_PROTOCOL)
                
        except Exception as e:
            raise IOError(f"Failed to save model to {filepath}: {str(e)}")
    
    @staticmethod
    def load_model(filepath: str):
        """
        Load a trained FunkSVD model from disk and restore its state.
        
        Args:
            filepath: Path to the saved model file
            
        Returns:
            Tuple of (model, metadata) where:
                - model: FunkSVD instance with restored parameters
                - metadata: Dictionary containing save timestamp and custom metadata
        
        Raises:
            FileNotFoundError: If model file doesn't exist
            ValueError: If model data is invalid or corrupted
            IOError: If load operation fails
        """
        # Check if file exists
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        try:
            # Load model data
            with open(filepath, 'rb') as f:
                model_data = pickle.load(f)
            
            # Validate model data structure
            required_keys = [
                'user_factors', 'item_factors', 'user_bias', 'item_bias',
                'global_mean', 'n_factors', 'learning_rate', 'reg_param',
                'n_epochs', 'n_users', 'n_items'
            ]
            
            missing_keys = [key for key in required_keys if key not in model_data]
            if missing_keys:
                raise ValueError(f"Invalid model file. Missing keys: {missing_keys}")
            
            # Validate matrix dimensions
            ModelPersistence._validate_dimensions(model_data)
            
            # Import FunkSVD here to avoid circular imports
            from src.funk_svd import FunkSVD
            
            # Create new model instance with saved hyperparameters
            model = FunkSVD(
                n_factors=model_data['n_factors'],
                learning_rate=model_data['learning_rate'],
                reg_param=model_data['reg_param'],
                n_epochs=model_data['n_epochs']
            )
            
            # Restore model parameters
            model.user_factors = model_data['user_factors']
            model.item_factors = model_data['item_factors']
            model.user_bias = model_data['user_bias']
            model.item_bias = model_data['item_bias']
            model.global_mean = model_data['global_mean']
            model.n_users = model_data['n_users']
            model.n_items = model_data['n_items']
            
            # Extract metadata
            metadata = {
                'save_timestamp': model_data.get('save_timestamp', 'Unknown'),
                'custom_metadata': model_data.get('metadata', {})
            }
            
            return model, metadata
            
        except pickle.UnpicklingError as e:
            raise ValueError(f"Corrupted model file: {str(e)}")
        except Exception as e:
            raise IOError(f"Failed to load model from {filepath}: {str(e)}")
    
    @staticmethod
    def _validate_dimensions(model_data: Dict) -> None:
        """
        Validate that matrix dimensions are consistent.
        
        Args:
            model_data: Dictionary containing model parameters
            
        Raises:
            ValueError: If dimensions are inconsistent
        """
        n_users = model_data['n_users']
        n_items = model_data['n_items']
        n_factors = model_data['n_factors']
        
        # Check user_factors dimensions
        if model_data['user_factors'].shape != (n_users, n_factors):
            raise ValueError(
                f"Invalid user_factors shape. Expected ({n_users}, {n_factors}), "
                f"got {model_data['user_factors'].shape}"
            )
        
        # Check item_factors dimensions
        if model_data['item_factors'].shape != (n_items, n_factors):
            raise ValueError(
                f"Invalid item_factors shape. Expected ({n_items}, {n_factors}), "
                f"got {model_data['item_factors'].shape}"
            )
        
        # Check user_bias dimensions
        if model_data['user_bias'].shape != (n_users,):
            raise ValueError(
                f"Invalid user_bias shape. Expected ({n_users},), "
                f"got {model_data['user_bias'].shape}"
            )
        
        # Check item_bias dimensions
        if model_data['item_bias'].shape != (n_items,):
            raise ValueError(
                f"Invalid item_bias shape. Expected ({n_items},), "
                f"got {model_data['item_bias'].shape}"
            )
    
    @staticmethod
    def save_mappings(user_mapping: Dict, item_mapping: Dict, filepath: str) -> None:
        """
        Save user and item mapping dictionaries to disk.
        
        Args:
            user_mapping: Dictionary mapping user names to integer indices
            item_mapping: Dictionary mapping item names to integer indices
            filepath: Path where mappings will be saved
            
        Raises:
            IOError: If save operation fails
        """
        mappings_data = {
            'user_mapping': user_mapping,
            'item_mapping': item_mapping,
            'save_timestamp': datetime.now().isoformat(),
            'n_users': len(user_mapping),
            'n_items': len(item_mapping)
        }
        
        try:
            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            
            # Save using pickle
            with open(filepath, 'wb') as f:
                pickle.dump(mappings_data, f, protocol=pickle.HIGHEST_PROTOCOL)
                
        except Exception as e:
            raise IOError(f"Failed to save mappings to {filepath}: {str(e)}")
    
    @staticmethod
    def load_mappings(filepath: str) -> Tuple[Dict, Dict]:
        """
        Load user and item mapping dictionaries from disk.
        
        Args:
            filepath: Path to the saved mappings file
            
        Returns:
            Tuple of (user_mapping, item_mapping) dictionaries
            
        Raises:
            FileNotFoundError: If mappings file doesn't exist
            ValueError: If mappings data is invalid
            IOError: If load operation fails
        """
        # Check if file exists
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Mappings file not found: {filepath}")
        
        try:
            # Load mappings data
            with open(filepath, 'rb') as f:
                mappings_data = pickle.load(f)
            
            # Validate mappings data structure
            if 'user_mapping' not in mappings_data or 'item_mapping' not in mappings_data:
                raise ValueError("Invalid mappings file. Missing user_mapping or item_mapping.")
            
            user_mapping = mappings_data['user_mapping']
            item_mapping = mappings_data['item_mapping']
            
            # Validate that mappings are dictionaries
            if not isinstance(user_mapping, dict) or not isinstance(item_mapping, dict):
                raise ValueError("Invalid mappings format. Expected dictionaries.")
            
            return user_mapping, item_mapping
            
        except pickle.UnpicklingError as e:
            raise ValueError(f"Corrupted mappings file: {str(e)}")
        except Exception as e:
            raise IOError(f"Failed to load mappings from {filepath}: {str(e)}")
