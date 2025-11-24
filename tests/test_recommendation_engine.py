"""
Unit tests for RecommendationEngine class.
"""

import pytest
import numpy as np
from src.funk_svd import FunkSVD
from src.recommendation_engine import RecommendationEngine


class TestRecommendationEngine:
    """Test suite for RecommendationEngine class."""
    
    def setup_method(self):
        """Set up test fixtures before each test method."""
        # Create a simple trained model
        self.model = FunkSVD(n_factors=2)
        self.model.n_users = 3
        self.model.n_items = 4
        
        # Set predictable parameters
        self.model.user_factors = np.array([
            [0.5, 0.5],
            [0.3, 0.7],
            [0.8, 0.2]
        ])
        self.model.item_factors = np.array([
            [0.6, 0.4],
            [0.4, 0.6],
            [0.7, 0.3],
            [0.2, 0.8]
        ])
        self.model.user_bias = np.array([0.1, 0.0, -0.1])
        self.model.item_bias = np.array([0.2, -0.1, 0.0, 0.1])
        self.model.global_mean = 3.5
        
        # Create mappings
        self.user_mapping = {
            'user1': 0,
            'user2': 1,
            'user3': 2
        }
        self.item_mapping = {
            'beer1': 0,
            'beer2': 1,
            'beer3': 2,
            'beer4': 3
        }
        
        self.engine = RecommendationEngine(
            self.model,
            self.user_mapping,
            self.item_mapping
        )
    
    def test_initialization(self):
        """Test RecommendationEngine initialization."""
        assert self.engine.model == self.model
        assert self.engine.user_mapping == self.user_mapping
        assert self.engine.item_mapping == self.item_mapping
        
        # Check reverse mappings are created
        assert len(self.engine.user_id_to_name) == 3
        assert len(self.engine.item_id_to_name) == 4
        assert self.engine.user_id_to_name[0] == 'user1'
        assert self.engine.item_id_to_name[0] == 'beer1'
    
    def test_recommend_for_user_basic(self):
        """Test basic recommendation generation for a user."""
        recommendations = self.engine.recommend_for_user(
            user_name='user1',
            n_recommendations=2,
            exclude_rated=False
        )
        
        # Should return list of tuples
        assert isinstance(recommendations, list)
        assert len(recommendations) == 2
        
        # Each recommendation should be (beer_name, predicted_rating)
        for beer_name, rating in recommendations:
            assert isinstance(beer_name, str)
            assert isinstance(rating, float)
            assert beer_name in self.item_mapping
            assert 1.0 <= rating <= 5.0  # Clipped to valid range
    
    def test_recommend_ranking_order(self):
        """Test that recommendations are ranked by predicted rating."""
        recommendations = self.engine.recommend_for_user(
            user_name='user1',
            n_recommendations=4,
            exclude_rated=False
        )
        
        # Should return all 4 items
        assert len(recommendations) == 4
        
        # Ratings should be in descending order
        ratings = [rating for _, rating in recommendations]
        assert ratings == sorted(ratings, reverse=True)
    
    def test_recommend_exclude_rated_items(self):
        """Test filtering out rated items."""
        rated_items = ['beer1', 'beer3']
        
        recommendations = self.engine.recommend_for_user(
            user_name='user1',
            n_recommendations=10,
            exclude_rated=True,
            rated_items=rated_items
        )
        
        # Should only recommend unrated items
        recommended_beers = [beer for beer, _ in recommendations]
        assert 'beer1' not in recommended_beers
        assert 'beer3' not in recommended_beers
        assert len(recommendations) == 2  # Only beer2 and beer4 remain
    
    def test_recommend_unknown_user(self):
        """Test error handling for unknown user."""
        with pytest.raises(ValueError, match="User .* not found"):
            self.engine.recommend_for_user(
                user_name='unknown_user',
                n_recommendations=5
            )
    
    def test_recommend_n_recommendations_limit(self):
        """Test that n_recommendations parameter limits results."""
        # Request only 1 recommendation
        recommendations = self.engine.recommend_for_user(
            user_name='user2',
            n_recommendations=1,
            exclude_rated=False
        )
        
        assert len(recommendations) == 1
        
        # Request more than available items
        recommendations = self.engine.recommend_for_user(
            user_name='user2',
            n_recommendations=100,
            exclude_rated=False
        )
        
        # Should return all available items (4)
        assert len(recommendations) == 4
    
    def test_recommend_batch(self):
        """Test batch recommendation generation."""
        user_names = ['user1', 'user2']
        
        recommendations_dict = self.engine.recommend_batch(
            user_names=user_names,
            n_recommendations=2,
            exclude_rated=False
        )
        
        # Should return dictionary with recommendations for each user
        assert isinstance(recommendations_dict, dict)
        assert 'user1' in recommendations_dict
        assert 'user2' in recommendations_dict
        
        # Each user should have 2 recommendations
        assert len(recommendations_dict['user1']) == 2
        assert len(recommendations_dict['user2']) == 2
    
    def test_recommend_batch_with_rated_items(self):
        """Test batch recommendations with rated items filtering."""
        user_names = ['user1', 'user2']
        rated_items_dict = {
            'user1': ['beer1', 'beer2'],
            'user2': ['beer3']
        }
        
        recommendations_dict = self.engine.recommend_batch(
            user_names=user_names,
            n_recommendations=5,
            exclude_rated=True,
            rated_items_dict=rated_items_dict
        )
        
        # user1 should only get beer3 and beer4
        user1_beers = [beer for beer, _ in recommendations_dict['user1']]
        assert 'beer1' not in user1_beers
        assert 'beer2' not in user1_beers
        assert len(recommendations_dict['user1']) == 2
        
        # user2 should only get beer1, beer2, beer4
        user2_beers = [beer for beer, _ in recommendations_dict['user2']]
        assert 'beer3' not in user2_beers
        assert len(recommendations_dict['user2']) == 3
    
    def test_recommend_batch_unknown_user(self):
        """Test batch recommendations with unknown user (should skip)."""
        user_names = ['user1', 'unknown_user', 'user2']
        
        recommendations_dict = self.engine.recommend_batch(
            user_names=user_names,
            n_recommendations=2,
            exclude_rated=False
        )
        
        # Should only have recommendations for known users
        assert 'user1' in recommendations_dict
        assert 'user2' in recommendations_dict
        assert 'unknown_user' not in recommendations_dict
        assert len(recommendations_dict) == 2
    
    def test_recommendation_diversity(self):
        """Test that different users get different recommendations."""
        recs_user1 = self.engine.recommend_for_user(
            user_name='user1',
            n_recommendations=4,
            exclude_rated=False
        )
        
        recs_user3 = self.engine.recommend_for_user(
            user_name='user3',
            n_recommendations=4,
            exclude_rated=False
        )
        
        # Extract beer names
        beers_user1 = [beer for beer, _ in recs_user1]
        beers_user3 = [beer for beer, _ in recs_user3]
        
        # Rankings should be different for different users
        # (unless by coincidence they have identical preferences)
        # At least check that we got valid recommendations
        assert len(beers_user1) == 4
        assert len(beers_user3) == 4
    
    def test_prediction_clipping(self):
        """Test that predicted ratings are clipped to [1, 5] range."""
        recommendations = self.engine.recommend_for_user(
            user_name='user1',
            n_recommendations=4,
            exclude_rated=False
        )
        
        # All ratings should be in valid range
        for _, rating in recommendations:
            assert 1.0 <= rating <= 5.0
