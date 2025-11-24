"""
TrainTestSplitter module for Beer Recommendation System.
Handles splitting dataset into training and testing sets.
"""

import pandas as pd
import numpy as np
from typing import Tuple


class TrainTestSplitter:
    """
    TrainTestSplitter class for splitting dataset into training and testing sets.
    
    Ensures that all users and items appear in the training set to avoid 
    cold-start issues during evaluation.
    """
    
    def __init__(self):
        """Initialize TrainTestSplitter."""
        pass
    
    def split(
        self, 
        df: pd.DataFrame, 
        test_ratio: float = 0.2, 
        random_state: int = 42
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split dataset into training and testing sets using random sampling.
        
        Args:
            df (pd.DataFrame): Dataset with columns [user_id, item_id, rating, ...]
            test_ratio (float): Ratio of data to use for testing (default: 0.2)
            random_state (int): Random seed for reproducibility (default: 42)
            
        Returns:
            Tuple[pd.DataFrame, pd.DataFrame]: Training set and testing set
            
        Raises:
            ValueError: If test_ratio is not between 0 and 1
            ValueError: If dataset is too small
        """
        # Validate test_ratio
        if not 0 < test_ratio < 1:
            raise ValueError(f"test_ratio must be between 0 and 1, got {test_ratio}")
        
        # Validate dataset size
        if len(df) < 10:
            raise ValueError(f"Dataset too small for splitting: {len(df)} samples")
        
        # Set random seed for reproducibility
        np.random.seed(random_state)
        
        # Shuffle the dataframe
        df_shuffled = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
        
        # Calculate split index
        n_test = int(len(df_shuffled) * test_ratio)
        n_train = len(df_shuffled) - n_test
        
        # Initial split
        train_df = df_shuffled.iloc[:n_train].copy()
        test_df = df_shuffled.iloc[n_train:].copy()
        
        # Ensure all users and items appear in training set
        train_users = set(train_df['user_id'].unique())
        train_items = set(train_df['item_id'].unique())
        
        # Move samples from test to train if they contain unseen users or items
        test_indices_to_move = []
        
        for idx, row in test_df.iterrows():
            user_id = row['user_id']
            item_id = row['item_id']
            
            # If user or item not in training set, move this sample to training
            if user_id not in train_users or item_id not in train_items:
                test_indices_to_move.append(idx)
                train_users.add(user_id)
                train_items.add(item_id)
        
        # Move identified samples from test to train
        if test_indices_to_move:
            samples_to_move = test_df.loc[test_indices_to_move]
            train_df = pd.concat([train_df, samples_to_move], ignore_index=True)
            test_df = test_df.drop(test_indices_to_move).reset_index(drop=True)
        
        return train_df, test_df
    
    def validate_split(
        self, 
        train_df: pd.DataFrame, 
        test_df: pd.DataFrame
    ) -> bool:
        """
        Validate that all users and items in test set exist in training set.
        
        Args:
            train_df (pd.DataFrame): Training set
            test_df (pd.DataFrame): Testing set
            
        Returns:
            bool: True if split is valid, False otherwise
        """
        # Get unique users and items from training set
        train_users = set(train_df['user_id'].unique())
        train_items = set(train_df['item_id'].unique())
        
        # Get unique users and items from test set
        test_users = set(test_df['user_id'].unique())
        test_items = set(test_df['item_id'].unique())
        
        # Check if all test users exist in training set
        unseen_users = test_users - train_users
        if unseen_users:
            print(f"Warning: {len(unseen_users)} users in test set not found in training set")
            return False
        
        # Check if all test items exist in training set
        unseen_items = test_items - train_items
        if unseen_items:
            print(f"Warning: {len(unseen_items)} items in test set not found in training set")
            return False
        
        return True
