"""
DataLoader module for Beer Recommendation System.
Handles loading, preprocessing, and encoding of Beer Reviews dataset.
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple


class DataLoader:
    """
    DataLoader class for loading and preprocessing Beer Reviews dataset.
    
    Attributes:
        user_mapping (Dict[str, int]): Mapping from user names to integer indices
        item_mapping (Dict[str, int]): Mapping from beer names to integer indices
    """
    
    def __init__(self):
        """Initialize DataLoader with empty mappings."""
        self._user_mapping: Dict[str, int] = {}
        self._item_mapping: Dict[str, int] = {}
    
    def load_data(self, filepath: str) -> pd.DataFrame:
        """
        Load Beer Reviews dataset from CSV file.
        
        Args:
            filepath (str): Path to the CSV file
            
        Returns:
            pd.DataFrame: Loaded dataset
            
        Raises:
            FileNotFoundError: If the file does not exist
            KeyError: If required columns are missing
        """
        try:
            df = pd.read_csv(filepath)
        except FileNotFoundError:
            raise FileNotFoundError(f"Dataset file not found: {filepath}")
        
        # Validate required columns exist
        required_columns = ['review_profilename', 'beer_name', 'review_overall']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            raise KeyError(f"Missing required columns: {missing_columns}")
        
        if df.empty:
            raise ValueError("Dataset is empty")
        
        return df
    
    def preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Preprocess the dataset by cleaning, handling missing values, 
        and aggregating duplicate ratings.
        
        Args:
            df (pd.DataFrame): Raw dataset
            
        Returns:
            pd.DataFrame: Preprocessed dataset with columns [user_name, item_name, rating]
        """
        # Extract relevant columns
        df_processed = df[['review_profilename', 'beer_name', 'review_overall']].copy()
        
        # Rename columns for clarity
        df_processed.columns = ['user_name', 'item_name', 'rating']
        
        # Handle missing values by dropping rows with NaN in critical columns
        df_processed = df_processed.dropna(subset=['user_name', 'item_name', 'rating'])
        
        # Aggregate duplicate user-item pairs by computing mean rating
        df_processed = df_processed.groupby(
            ['user_name', 'item_name'], 
            as_index=False
        )['rating'].mean()
        
        return df_processed
    
    def encode_ids(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int], Dict[str, int]]:
        """
        Encode user names and beer names to sequential integer indices.
        
        Args:
            df (pd.DataFrame): Preprocessed dataset with columns [user_name, item_name, rating]
            
        Returns:
            Tuple containing:
                - pd.DataFrame: Dataset with encoded IDs [user_id, item_id, rating, user_name, item_name]
                - Dict[str, int]: User mapping dictionary
                - Dict[str, int]: Item mapping dictionary
        """
        # Create user mapping
        unique_users = df['user_name'].unique()
        self._user_mapping = {user: idx for idx, user in enumerate(unique_users)}
        
        # Create item mapping
        unique_items = df['item_name'].unique()
        self._item_mapping = {item: idx for idx, item in enumerate(unique_items)}
        
        # Create encoded dataframe
        df_encoded = df.copy()
        df_encoded['user_id'] = df_encoded['user_name'].map(self._user_mapping)
        df_encoded['item_id'] = df_encoded['item_name'].map(self._item_mapping)
        
        # Reorder columns: user_id, item_id, rating, user_name, item_name
        df_encoded = df_encoded[['user_id', 'item_id', 'rating', 'user_name', 'item_name']]
        
        return df_encoded, self._user_mapping, self._item_mapping
    
    def get_user_mapping(self) -> Dict[str, int]:
        """
        Get the user mapping dictionary.
        
        Returns:
            Dict[str, int]: Mapping from user names to integer indices
        """
        return self._user_mapping.copy()
    
    def get_item_mapping(self) -> Dict[str, int]:
        """
        Get the item mapping dictionary.
        
        Returns:
            Dict[str, int]: Mapping from beer names to integer indices
        """
        return self._item_mapping.copy()
