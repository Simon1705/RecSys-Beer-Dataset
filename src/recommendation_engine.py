"""
RecommendationEngine module for Beer Recommendation System.
Generates beer recommendations for users based on trained Funk-SVD model.
"""

import numpy as np
from typing import Dict, List, Tuple
from src.funk_svd import FunkSVD


class RecommendationEngine:
    """
    RecommendationEngine class for generating beer recommendations.
    
    Uses a trained Funk-SVD model to predict ratings and recommend
    beers that users are likely to enjoy.
    
    Attributes:
        model (FunkSVD): Trained Funk-SVD model
        user_mapping (Dict[str, int]): Mapping from user names to integer indices
        item_mapping (Dict[str, int]): Mapping from beer names to integer indices
    """
    
    def __init__(
        self,
        model: FunkSVD,
        user_mapping: Dict[str, int],
        item_mapping: Dict[str, int]
    ):
        """
        Initialize RecommendationEngine with trained model and mappings.
        
        Args:
            model: Trained Funk-SVD model
            user_mapping: Dictionary mapping user names to integer indices
            item_mapping: Dictionary mapping beer names to integer indices
        """
        self.model = model
        self.user_mapping = user_mapping
        self.item_mapping = item_mapping
        
        # Create reverse mappings for converting indices back to names
        self.user_id_to_name = {idx: name for name, idx in user_mapping.items()}
        self.item_id_to_name = {idx: name for name, idx in item_mapping.items()}
    
    def recommend_for_user(
        self,
        user_name: str,
        n_recommendations: int = 10,
        exclude_rated: bool = True,
        rated_items: List[str] = None
    ) -> List[Tuple[str, float]]:
        """
        Generate top-N beer recommendations for a single user.
        
        Args:
            user_name: Name of the user to generate recommendations for
            n_recommendations: Number of recommendations to return
            exclude_rated: If True, exclude beers the user has already rated
            rated_items: List of beer names the user has already rated (optional)
        
        Returns:
            List of tuples (beer_name, predicted_rating) sorted by rating descending
            
        Raises:
            ValueError: If user_name is not found in user_mapping
        """
        # Check if user exists in mapping
        if user_name not in self.user_mapping:
            raise ValueError(f"User '{user_name}' not found in user mapping")
        
        # Get user ID
        user_id = self.user_mapping[user_name]
        
        # Get all item IDs
        all_item_ids = np.arange(self.model.n_items)
        
        # Filter out rated items if requested
        if exclude_rated and rated_items is not None:
            # Convert rated item names to IDs
            rated_item_ids = set()
            for item_name in rated_items:
                if item_name in self.item_mapping:
                    rated_item_ids.add(self.item_mapping[item_name])
            
            # Keep only unrated items
            unrated_mask = np.array([item_id not in rated_item_ids for item_id in all_item_ids])
            item_ids_to_predict = all_item_ids[unrated_mask]
        else:
            item_ids_to_predict = all_item_ids
        
        # Compute predictions for all unrated items
        user_ids = np.full(len(item_ids_to_predict), user_id)
        predicted_ratings = self.model.predict_all(user_ids, item_ids_to_predict)
        
        # Clip predictions to valid rating range [1, 5]
        predicted_ratings = np.clip(predicted_ratings, 1.0, 5.0)
        
        # Create list of (item_id, predicted_rating) tuples
        predictions = list(zip(item_ids_to_predict, predicted_ratings))
        
        # Sort by predicted rating in descending order
        predictions.sort(key=lambda x: x[1], reverse=True)
        
        # Take top N recommendations
        top_predictions = predictions[:n_recommendations]
        
        # Convert item IDs back to beer names
        recommendations = [
            (self.item_id_to_name[item_id], float(rating))
            for item_id, rating in top_predictions
        ]
        
        return recommendations
    
    def recommend_batch(
        self,
        user_names: List[str],
        n_recommendations: int = 10,
        exclude_rated: bool = True,
        rated_items_dict: Dict[str, List[str]] = None
    ) -> Dict[str, List[Tuple[str, float]]]:
        """
        Generate recommendations for multiple users in batch.
        
        Args:
            user_names: List of user names to generate recommendations for
            n_recommendations: Number of recommendations per user
            exclude_rated: If True, exclude beers users have already rated
            rated_items_dict: Dictionary mapping user names to lists of rated beer names
        
        Returns:
            Dictionary mapping user names to their recommendation lists
        """
        recommendations_dict = {}
        
        for user_name in user_names:
            # Get rated items for this user if available
            rated_items = None
            if rated_items_dict is not None and user_name in rated_items_dict:
                rated_items = rated_items_dict[user_name]
            
            try:
                # Generate recommendations for this user
                recommendations = self.recommend_for_user(
                    user_name=user_name,
                    n_recommendations=n_recommendations,
                    exclude_rated=exclude_rated,
                    rated_items=rated_items
                )
                recommendations_dict[user_name] = recommendations
            except ValueError as e:
                # Skip users not found in mapping
                print(f"Warning: {e}")
                continue
        
        return recommendations_dict
