"""
Unit tests for DataLoader class.
"""

import pytest
import pandas as pd
import numpy as np
import tempfile
import os
from src.data_loader import DataLoader


class TestDataLoader:
    """Test suite for DataLoader class."""
    
    def test_load_data_success(self):
        """Test successful data loading from CSV."""
        # Create temporary CSV file
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.csv') as f:
            f.write('review_profilename,beer_name,review_overall\n')
            f.write('user1,beer1,4.5\n')
            f.write('user2,beer2,3.0\n')
            temp_path = f.name
        
        try:
            loader = DataLoader()
            df = loader.load_data(temp_path)
            
            assert len(df) == 2
            assert 'review_profilename' in df.columns
            assert 'beer_name' in df.columns
            assert 'review_overall' in df.columns
        finally:
            os.unlink(temp_path)
    
    def test_load_data_file_not_found(self):
        """Test FileNotFoundError when file doesn't exist."""
        loader = DataLoader()
        with pytest.raises(FileNotFoundError):
            loader.load_data('nonexistent_file.csv')
    
    def test_preprocess_data(self):
        """Test data preprocessing including duplicate aggregation."""
        loader = DataLoader()
        
        # Create sample dataframe with duplicates
        df = pd.DataFrame({
            'review_profilename': ['user1', 'user1', 'user2', 'user2'],
            'beer_name': ['beer1', 'beer1', 'beer2', 'beer3'],
            'review_overall': [4.0, 5.0, 3.0, 2.0]
        })
        
        df_processed = loader.preprocess_data(df)
        
        # Check column names
        assert list(df_processed.columns) == ['user_name', 'item_name', 'rating']
        
        # Check duplicate aggregation (user1-beer1 should be averaged to 4.5)
        user1_beer1 = df_processed[
            (df_processed['user_name'] == 'user1') & 
            (df_processed['item_name'] == 'beer1')
        ]
        assert len(user1_beer1) == 1
        assert user1_beer1['rating'].values[0] == 4.5
        
        # Check total rows (3 unique user-item pairs)
        assert len(df_processed) == 3
    
    def test_encode_ids(self):
        """Test encoding of user and item names to integer indices."""
        loader = DataLoader()
        
        # Create sample preprocessed dataframe
        df = pd.DataFrame({
            'user_name': ['user1', 'user2', 'user1'],
            'item_name': ['beer1', 'beer2', 'beer3'],
            'rating': [4.0, 3.0, 5.0]
        })
        
        df_encoded, user_mapping, item_mapping = loader.encode_ids(df)
        
        # Check encoded columns exist
        assert 'user_id' in df_encoded.columns
        assert 'item_id' in df_encoded.columns
        
        # Check mappings are created
        assert len(user_mapping) == 2  # 2 unique users
        assert len(item_mapping) == 3  # 3 unique items
        
        # Check encoding consistency
        assert df_encoded.loc[0, 'user_id'] == user_mapping['user1']
        assert df_encoded.loc[0, 'item_id'] == item_mapping['beer1']
        
        # Check all user_ids are valid integers
        assert df_encoded['user_id'].dtype in [np.int64, np.int32]
        assert df_encoded['item_id'].dtype in [np.int64, np.int32]
    
    def test_get_mappings(self):
        """Test getter methods for mappings."""
        loader = DataLoader()
        
        df = pd.DataFrame({
            'user_name': ['user1', 'user2'],
            'item_name': ['beer1', 'beer2'],
            'rating': [4.0, 3.0]
        })
        
        loader.encode_ids(df)
        
        user_mapping = loader.get_user_mapping()
        item_mapping = loader.get_item_mapping()
        
        assert isinstance(user_mapping, dict)
        assert isinstance(item_mapping, dict)
        assert len(user_mapping) == 2
        assert len(item_mapping) == 2
