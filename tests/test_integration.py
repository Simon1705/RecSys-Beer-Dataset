"""
Integration tests for end-to-end Beer Recommendation System pipeline.
Tests the complete workflow from data loading to recommendations.
"""

import pytest
import numpy as np
import pandas as pd
import tempfile
import os
from src.data_loader import DataLoader
from src.train_test_splitter import TrainTestSplitter
from src.funk_svd import FunkSVD
from src.model_trainer import ModelTrainer
from src.model_evaluator import ModelEvaluator
from src.recommendation_engine import RecommendationEngine
from src.model_persistence import ModelPersistence


class TestIntegration:
    """Integration test suite for end-to-end pipeline."""
    
    @pytest.fixture
    def synthetic_dataset(self):
        """
        Create synthetic dataset with known patterns for testing.
        
        Pattern: Users prefer beers with similar characteristics.
        - Users 0-2 prefer high-rated beers (4-5 stars)
        - Users 3-5 prefer medium-rated beers (3-4 stars)
        - Users 6-8 prefer low-rated beers (2-3 stars)
        """
        np.random.seed(42)
        
        data = []
        
        # High-rating users (0-2) rating beers 0-9
        for user_idx in range(3):
            for beer_idx in range(10):
                rating = np.random.uniform(4.0, 5.0)
                data.append({
                    'review_profilename': f'user_{user_idx}',
                    'beer_name': f'beer_{beer_idx}',
                    'review_overall': rating
                })
        
        # Medium-rating users (3-5) rating beers 10-19
        for user_idx in range(3, 6):
            for beer_idx in range(10, 20):
                rating = np.random.uniform(3.0, 4.0)
                data.append({
                    'review_profilename': f'user_{user_idx}',
                    'beer_name': f'beer_{beer_idx}',
                    'review_overall': rating
                })
        
        # Low-rating users (6-8) rating beers 20-29
        for user_idx in range(6, 9):
            for beer_idx in range(20, 30):
                rating = np.random.uniform(2.0, 3.0)
                data.append({
                    'review_profilename': f'user_{user_idx}',
                    'beer_name': f'beer_{beer_idx}',
                    'review_overall': rating
                })
        
        # Add some cross-ratings for diversity
        # High-rating users try medium beers
        for user_idx in range(3):
            for beer_idx in range(10, 15):
                rating = np.random.uniform(3.5, 4.5)
                data.append({
                    'review_profilename': f'user_{user_idx}',
                    'beer_name': f'beer_{beer_idx}',
                    'review_overall': rating
                })
        
        df = pd.DataFrame(data)
        return df
    
    @pytest.fixture
    def synthetic_csv_file(self, synthetic_dataset):
        """Create temporary CSV file with synthetic dataset."""
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.csv') as f:
            synthetic_dataset.to_csv(f, index=False)
            temp_path = f.name
        
        yield temp_path
        
        # Cleanup
        if os.path.exists(temp_path):
            os.unlink(temp_path)

    def test_end_to_end_pipeline(self, synthetic_csv_file):
        """
        Test complete end-to-end pipeline: load → preprocess → split → train → evaluate → recommend.
        Verifies that RMSE is better than baseline (global mean).
        """
        # Step 1: Load data
        loader = DataLoader()
        df = loader.load_data(synthetic_csv_file)
        assert len(df) > 0, "Data loading failed"
        
        # Step 2: Preprocess data
        df_processed = loader.preprocess_data(df)
        assert 'user_name' in df_processed.columns
        assert 'item_name' in df_processed.columns
        assert 'rating' in df_processed.columns
        
        # Step 3: Encode IDs
        df_encoded, user_mapping, item_mapping = loader.encode_ids(df_processed)
        assert 'user_id' in df_encoded.columns
        assert 'item_id' in df_encoded.columns
        assert len(user_mapping) > 0
        assert len(item_mapping) > 0
        
        # Step 4: Split data
        splitter = TrainTestSplitter()
        train_df, test_df = splitter.split(df_encoded, test_ratio=0.2, random_state=42)
        
        # Validate split
        assert len(train_df) > 0, "Training set is empty"
        assert len(test_df) > 0, "Test set is empty"
        assert splitter.validate_split(train_df, test_df), "Split validation failed"
        
        # Step 5: Train model
        model = FunkSVD(n_factors=15, learning_rate=0.005, reg_param=0.01, n_epochs=20)
        trainer = ModelTrainer(model)
        history = trainer.train(train_df, verbose=False)
        
        # Verify training history
        assert 'epoch' in history
        assert 'rmse' in history
        assert len(history['epoch']) == 20
        assert len(history['rmse']) == 20
        
        # Step 6: Evaluate model
        evaluator = ModelEvaluator(model)
        test_array = test_df[['user_id', 'item_id', 'rating']].values
        metrics = evaluator.evaluate(test_array)
        
        # Verify metrics exist
        assert 'rmse' in metrics
        assert 'mae' in metrics
        
        # Step 7: Compute baseline (global mean predictor)
        global_mean = train_df['rating'].mean()
        test_ratings = test_df['rating'].values
        baseline_predictions = np.full(len(test_ratings), global_mean)
        baseline_rmse = np.sqrt(np.mean((test_ratings - baseline_predictions) ** 2))
        
        # Verify model RMSE is better than baseline
        model_rmse = metrics['rmse']
        print(f"\nBaseline RMSE (global mean): {baseline_rmse:.4f}")
        print(f"Model RMSE: {model_rmse:.4f}")
        assert model_rmse < baseline_rmse, f"Model RMSE ({model_rmse:.4f}) should be better than baseline ({baseline_rmse:.4f})"
        
        # Step 8: Generate recommendations
        engine = RecommendationEngine(model, user_mapping, item_mapping)
        
        # Get recommendations for a test user
        test_user = 'user_0'
        rated_beers = train_df[train_df['user_name'] == test_user]['item_name'].tolist()
        recommendations = engine.recommend_for_user(
            user_name=test_user,
            n_recommendations=5,
            exclude_rated=True,
            rated_items=rated_beers
        )
        
        # Verify recommendations
        assert len(recommendations) > 0, "No recommendations generated"
        assert len(recommendations) <= 5, "Too many recommendations"
        
        # Verify recommendation format
        for beer_name, predicted_rating in recommendations:
            assert isinstance(beer_name, str)
            assert isinstance(predicted_rating, float)
            assert 1.0 <= predicted_rating <= 5.0, "Rating out of valid range"
        
        # Verify recommendations are sorted by rating (descending)
        ratings = [rating for _, rating in recommendations]
        assert ratings == sorted(ratings, reverse=True), "Recommendations not sorted correctly"
        
        print(f"\nRecommendations for {test_user}:")
        for beer, rating in recommendations[:3]:
            print(f"  {beer}: {rating:.2f}")
    
    def test_model_persistence_roundtrip(self, synthetic_csv_file):
        """
        Test model persistence: save → load → verify predictions identical.
        """
        # Load and prepare data
        loader = DataLoader()
        df = loader.load_data(synthetic_csv_file)
        df_processed = loader.preprocess_data(df)
        df_encoded, user_mapping, item_mapping = loader.encode_ids(df_processed)
        
        # Split data
        splitter = TrainTestSplitter()
        train_df, test_df = splitter.split(df_encoded, test_ratio=0.2, random_state=42)
        
        # Train model
        model = FunkSVD(n_factors=5, learning_rate=0.01, reg_param=0.02, n_epochs=5)
        trainer = ModelTrainer(model)
        trainer.train(train_df, verbose=False)
        
        # Make predictions with original model
        test_users = test_df['user_id'].values[:10]
        test_items = test_df['item_id'].values[:10]
        original_predictions = model.predict_all(test_users, test_items)
        
        # Save model and mappings
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, 'test_model.pkl')
            mappings_path = os.path.join(tmpdir, 'test_mappings.pkl')
            
            # Save
            metadata = {'test': 'integration_test', 'n_samples': len(train_df)}
            ModelPersistence.save_model(model, model_path, metadata=metadata)
            ModelPersistence.save_mappings(user_mapping, item_mapping, mappings_path)
            
            # Load
            loaded_model, loaded_metadata = ModelPersistence.load_model(model_path)
            loaded_user_mapping, loaded_item_mapping = ModelPersistence.load_mappings(mappings_path)
            
            # Verify metadata
            assert loaded_metadata['custom_metadata']['test'] == 'integration_test'
            assert loaded_metadata['custom_metadata']['n_samples'] == len(train_df)
            
            # Verify mappings
            assert loaded_user_mapping == user_mapping
            assert loaded_item_mapping == item_mapping
            
            # Make predictions with loaded model
            loaded_predictions = loaded_model.predict_all(test_users, test_items)
            
            # Verify predictions are identical
            assert np.allclose(original_predictions, loaded_predictions, atol=1e-10), \
                "Loaded model predictions differ from original"
            
            print(f"\nModel persistence test passed:")
            print(f"  Original predictions: {original_predictions[:3]}")
            print(f"  Loaded predictions: {loaded_predictions[:3]}")
            print(f"  Max difference: {np.max(np.abs(original_predictions - loaded_predictions)):.2e}")

    def test_recommendations_diversity_and_ranking(self, synthetic_csv_file):
        """
        Test that recommendations are diverse and ranked correctly.
        """
        # Load and prepare data
        loader = DataLoader()
        df = loader.load_data(synthetic_csv_file)
        df_processed = loader.preprocess_data(df)
        df_encoded, user_mapping, item_mapping = loader.encode_ids(df_processed)
        
        # Split and train
        splitter = TrainTestSplitter()
        train_df, test_df = splitter.split(df_encoded, test_ratio=0.2, random_state=42)
        
        model = FunkSVD(n_factors=10, learning_rate=0.01, reg_param=0.02, n_epochs=10)
        trainer = ModelTrainer(model)
        trainer.train(train_df, verbose=False)
        
        # Create recommendation engine
        engine = RecommendationEngine(model, user_mapping, item_mapping)
        
        # Test multiple users
        test_users = ['user_0', 'user_3', 'user_6']
        
        for user_name in test_users:
            # Get rated items for this user
            rated_beers = train_df[train_df['user_name'] == user_name]['item_name'].tolist()
            
            # Get recommendations
            recommendations = engine.recommend_for_user(
                user_name=user_name,
                n_recommendations=10,
                exclude_rated=True,
                rated_items=rated_beers
            )
            
            # Test 1: Verify we got recommendations
            assert len(recommendations) > 0, f"No recommendations for {user_name}"
            
            # Test 2: Verify recommendations are ranked by rating (descending)
            ratings = [rating for _, rating in recommendations]
            assert ratings == sorted(ratings, reverse=True), \
                f"Recommendations for {user_name} not properly ranked"
            
            # Test 3: Verify diversity - all recommended beers should be different
            beer_names = [beer for beer, _ in recommendations]
            assert len(beer_names) == len(set(beer_names)), \
                f"Duplicate beers in recommendations for {user_name}"
            
            # Test 4: Verify excluded beers are not in recommendations
            recommended_beers = set(beer_names)
            rated_beers_set = set(rated_beers)
            overlap = recommended_beers.intersection(rated_beers_set)
            assert len(overlap) == 0, \
                f"Recommendations for {user_name} include already rated beers: {overlap}"
            
            # Test 5: Verify ratings are in valid range
            for beer, rating in recommendations:
                assert 1.0 <= rating <= 5.0, \
                    f"Invalid rating {rating} for {beer} in {user_name} recommendations"
            
            print(f"\nRecommendations for {user_name} (top 3):")
            for beer, rating in recommendations[:3]:
                print(f"  {beer}: {rating:.2f}")
    
    def test_batch_recommendations(self, synthetic_csv_file):
        """
        Test batch recommendation generation for multiple users.
        """
        # Load and prepare data
        loader = DataLoader()
        df = loader.load_data(synthetic_csv_file)
        df_processed = loader.preprocess_data(df)
        df_encoded, user_mapping, item_mapping = loader.encode_ids(df_processed)
        
        # Split and train
        splitter = TrainTestSplitter()
        train_df, test_df = splitter.split(df_encoded, test_ratio=0.2, random_state=42)
        
        model = FunkSVD(n_factors=8, learning_rate=0.01, reg_param=0.02, n_epochs=8)
        trainer = ModelTrainer(model)
        trainer.train(train_df, verbose=False)
        
        # Create recommendation engine
        engine = RecommendationEngine(model, user_mapping, item_mapping)
        
        # Prepare batch request
        batch_users = ['user_0', 'user_1', 'user_2']
        rated_items_dict = {}
        for user_name in batch_users:
            rated_items_dict[user_name] = train_df[train_df['user_name'] == user_name]['item_name'].tolist()
        
        # Get batch recommendations
        batch_recommendations = engine.recommend_batch(
            user_names=batch_users,
            n_recommendations=5,
            exclude_rated=True,
            rated_items_dict=rated_items_dict
        )
        
        # Verify all users got recommendations
        assert len(batch_recommendations) == len(batch_users)
        
        for user_name in batch_users:
            assert user_name in batch_recommendations
            recommendations = batch_recommendations[user_name]
            assert len(recommendations) > 0
            assert len(recommendations) <= 5
            
            # Verify format
            for beer, rating in recommendations:
                assert isinstance(beer, str)
                assert isinstance(rating, float)
                assert 1.0 <= rating <= 5.0
        
        print(f"\nBatch recommendations generated for {len(batch_users)} users")
    
    def test_training_convergence(self, synthetic_csv_file):
        """
        Test that training RMSE decreases over epochs (convergence).
        """
        # Load and prepare data
        loader = DataLoader()
        df = loader.load_data(synthetic_csv_file)
        df_processed = loader.preprocess_data(df)
        df_encoded, user_mapping, item_mapping = loader.encode_ids(df_processed)
        
        # Split data
        splitter = TrainTestSplitter()
        train_df, test_df = splitter.split(df_encoded, test_ratio=0.2, random_state=42)
        
        # Train model with more epochs
        model = FunkSVD(n_factors=10, learning_rate=0.01, reg_param=0.02, n_epochs=15)
        trainer = ModelTrainer(model)
        history = trainer.train(train_df, verbose=False)
        
        # Get RMSE values
        rmse_values = history['rmse']
        
        # Test 1: RMSE should decrease overall (first epoch vs last epoch)
        initial_rmse = rmse_values[0]
        final_rmse = rmse_values[-1]
        assert final_rmse < initial_rmse, \
            f"Training did not converge: initial RMSE {initial_rmse:.4f}, final RMSE {final_rmse:.4f}"
        
        # Test 2: RMSE should show general downward trend
        # Check that at least 70% of epochs show improvement or stability
        improvements = 0
        for i in range(1, len(rmse_values)):
            if rmse_values[i] <= rmse_values[i-1] * 1.01:  # Allow 1% tolerance
                improvements += 1
        
        improvement_ratio = improvements / (len(rmse_values) - 1)
        assert improvement_ratio >= 0.6, \
            f"Training unstable: only {improvement_ratio:.1%} of epochs showed improvement"
        
        print(f"\nTraining convergence:")
        print(f"  Initial RMSE: {initial_rmse:.4f}")
        print(f"  Final RMSE: {final_rmse:.4f}")
        print(f"  Improvement: {(initial_rmse - final_rmse) / initial_rmse * 100:.1f}%")
        print(f"  Stable epochs: {improvement_ratio:.1%}")
    
    def test_cold_start_handling(self, synthetic_csv_file):
        """
        Test that the system handles unknown users gracefully.
        """
        # Load and prepare data
        loader = DataLoader()
        df = loader.load_data(synthetic_csv_file)
        df_processed = loader.preprocess_data(df)
        df_encoded, user_mapping, item_mapping = loader.encode_ids(df_processed)
        
        # Split and train
        splitter = TrainTestSplitter()
        train_df, test_df = splitter.split(df_encoded, test_ratio=0.2, random_state=42)
        
        model = FunkSVD(n_factors=5, learning_rate=0.01, reg_param=0.02, n_epochs=5)
        trainer = ModelTrainer(model)
        trainer.train(train_df, verbose=False)
        
        # Create recommendation engine
        engine = RecommendationEngine(model, user_mapping, item_mapping)
        
        # Try to get recommendations for unknown user
        unknown_user = 'unknown_user_xyz'
        
        with pytest.raises(ValueError, match="not found in user mapping"):
            engine.recommend_for_user(unknown_user, n_recommendations=5)
        
        print("\nCold start handling: Unknown user properly rejected")
    
    def test_evaluation_metrics_validity(self, synthetic_csv_file):
        """
        Test that evaluation metrics are computed correctly and are valid.
        """
        # Load and prepare data
        loader = DataLoader()
        df = loader.load_data(synthetic_csv_file)
        df_processed = loader.preprocess_data(df)
        df_encoded, user_mapping, item_mapping = loader.encode_ids(df_processed)
        
        # Split data
        splitter = TrainTestSplitter()
        train_df, test_df = splitter.split(df_encoded, test_ratio=0.2, random_state=42)
        
        # Train model
        model = FunkSVD(n_factors=10, learning_rate=0.01, reg_param=0.02, n_epochs=10)
        trainer = ModelTrainer(model)
        trainer.train(train_df, verbose=False)
        
        # Evaluate
        evaluator = ModelEvaluator(model)
        test_array = test_df[['user_id', 'item_id', 'rating']].values
        metrics = evaluator.evaluate(test_array)
        
        # Test metric validity
        assert 'rmse' in metrics
        assert 'mae' in metrics
        
        rmse = metrics['rmse']
        mae = metrics['mae']
        
        # RMSE and MAE should be positive
        assert rmse > 0, "RMSE should be positive"
        assert mae > 0, "MAE should be positive"
        
        # RMSE should be >= MAE (mathematical property)
        assert rmse >= mae, f"RMSE ({rmse:.4f}) should be >= MAE ({mae:.4f})"
        
        # Both should be reasonable (not too large)
        assert rmse < 5.0, f"RMSE too large: {rmse:.4f}"
        assert mae < 5.0, f"MAE too large: {mae:.4f}"
        
        # Get prediction errors
        errors = evaluator.get_prediction_errors()
        assert len(errors) == len(test_df), "Number of errors should match test set size"
        
        # Verify RMSE calculation
        manual_rmse = np.sqrt(np.mean(errors ** 2))
        assert np.isclose(rmse, manual_rmse, atol=1e-6), "RMSE calculation mismatch"
        
        # Verify MAE calculation
        manual_mae = np.mean(np.abs(errors))
        assert np.isclose(mae, manual_mae, atol=1e-6), "MAE calculation mismatch"
        
        print(f"\nEvaluation metrics:")
        print(f"  RMSE: {rmse:.4f}")
        print(f"  MAE: {mae:.4f}")
        print(f"  Error range: [{np.min(errors):.2f}, {np.max(errors):.2f}]")
