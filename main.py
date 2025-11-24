"""
Main pipeline script for Beer Recommendation System using Funk-SVD.

This script orchestrates the full pipeline: load data → preprocess → split → 
train → evaluate → recommend → visualize.
"""

import argparse
import logging
import os
import sys
from datetime import datetime
import pandas as pd
import numpy as np

from src.data_loader import DataLoader
from src.train_test_splitter import TrainTestSplitter
from src.funk_svd import FunkSVD
from src.model_trainer import ModelTrainer
from src.model_evaluator import ModelEvaluator
from src.recommendation_engine import RecommendationEngine
from src.model_persistence import ModelPersistence
from src.visualizer import Visualizer


def setup_logging(log_level: str = 'INFO') -> None:
    """
    Setup logging configuration.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
    """
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )


def parse_arguments():
    """
    Parse command line arguments.
    
    Returns:
        Parsed arguments namespace
    """
    parser = argparse.ArgumentParser(
        description='Beer Recommendation System using Funk-SVD',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Data arguments
    parser.add_argument(
        '--data_path',
        type=str,
        required=True,
        help='Path to the Beer Reviews CSV file'
    )
    
    # Model hyperparameters
    parser.add_argument(
        '--n_factors',
        type=int,
        default=50,
        help='Number of latent factors (k)'
    )
    
    parser.add_argument(
        '--learning_rate',
        type=float,
        default=0.005,
        help='Learning rate for SGD (alpha)'
    )
    
    parser.add_argument(
        '--reg_param',
        type=float,
        default=0.02,
        help='Regularization parameter (lambda)'
    )
    
    parser.add_argument(
        '--n_epochs',
        type=int,
        default=20,
        help='Number of training epochs'
    )
    
    # Data split arguments
    parser.add_argument(
        '--test_ratio',
        type=float,
        default=0.2,
        help='Ratio of data to use for testing'
    )
    
    parser.add_argument(
        '--random_state',
        type=int,
        default=42,
        help='Random seed for reproducibility'
    )
    
    # Output arguments
    parser.add_argument(
        '--output_dir',
        type=str,
        default='outputs',
        help='Directory to save outputs (models, plots)'
    )
    
    parser.add_argument(
        '--model_name',
        type=str,
        default='funk_svd_model',
        help='Name for saved model files'
    )
    
    # Recommendation arguments
    parser.add_argument(
        '--n_recommendations',
        type=int,
        default=10,
        help='Number of recommendations to generate per user'
    )
    
    parser.add_argument(
        '--sample_users',
        type=int,
        default=5,
        help='Number of sample users to generate recommendations for'
    )
    
    # Logging arguments
    parser.add_argument(
        '--log_level',
        type=str,
        default='INFO',
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
        help='Logging level'
    )
    
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose training output'
    )
    
    return parser.parse_args()


def main():
    """
    Main pipeline function that orchestrates the full workflow.
    """
    # Parse arguments
    args = parse_arguments()
    
    # Setup logging
    setup_logging(args.log_level)
    logger = logging.getLogger(__name__)
    
    logger.info("=" * 80)
    logger.info("Beer Recommendation System - Funk-SVD")
    logger.info("=" * 80)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    logger.info(f"Output directory: {args.output_dir}")
    
    # ========== STEP 1: Load Data ==========
    logger.info("\n" + "=" * 80)
    logger.info("STEP 1: Loading Data")
    logger.info("=" * 80)
    
    try:
        data_loader = DataLoader()
        df_raw = data_loader.load_data(args.data_path)
        logger.info(f"Loaded {len(df_raw):,} records from {args.data_path}")
    except Exception as e:
        logger.error(f"Failed to load data: {e}")
        sys.exit(1)
    
    # ========== STEP 2: Preprocess Data ==========
    logger.info("\n" + "=" * 80)
    logger.info("STEP 2: Preprocessing Data")
    logger.info("=" * 80)
    
    df_processed = data_loader.preprocess_data(df_raw)
    logger.info(f"Preprocessed data: {len(df_processed):,} records")
    logger.info(f"Unique users: {df_processed['user_name'].nunique():,}")
    logger.info(f"Unique beers: {df_processed['item_name'].nunique():,}")
    
    # Encode IDs
    df_encoded, user_mapping, item_mapping = data_loader.encode_ids(df_processed)
    logger.info(f"Encoded {len(user_mapping):,} users and {len(item_mapping):,} items")
    
    # ========== STEP 3: Split Data ==========
    logger.info("\n" + "=" * 80)
    logger.info("STEP 3: Splitting Data")
    logger.info("=" * 80)
    
    splitter = TrainTestSplitter()
    train_df, test_df = splitter.split(
        df_encoded,
        test_ratio=args.test_ratio,
        random_state=args.random_state
    )
    
    logger.info(f"Training set: {len(train_df):,} samples ({len(train_df)/len(df_encoded)*100:.1f}%)")
    logger.info(f"Test set: {len(test_df):,} samples ({len(test_df)/len(df_encoded)*100:.1f}%)")
    
    # Validate split
    is_valid = splitter.validate_split(train_df, test_df)
    if is_valid:
        logger.info("Split validation: PASSED")
    else:
        logger.warning("Split validation: FAILED - Some users/items in test set not in training set")
    
    # ========== STEP 4: Train Model ==========
    logger.info("\n" + "=" * 80)
    logger.info("STEP 4: Training Model")
    logger.info("=" * 80)
    
    logger.info(f"Hyperparameters:")
    logger.info(f"  - n_factors: {args.n_factors}")
    logger.info(f"  - learning_rate: {args.learning_rate}")
    logger.info(f"  - reg_param: {args.reg_param}")
    logger.info(f"  - n_epochs: {args.n_epochs}")
    
    # Initialize model
    model = FunkSVD(
        n_factors=args.n_factors,
        learning_rate=args.learning_rate,
        reg_param=args.reg_param,
        n_epochs=args.n_epochs
    )
    
    # Train model
    trainer = ModelTrainer(model)
    training_history = trainer.train(train_df, verbose=args.verbose)
    
    logger.info(f"Training completed. Final RMSE: {training_history['rmse'][-1]:.4f}")
    
    # ========== STEP 5: Evaluate Model ==========
    logger.info("\n" + "=" * 80)
    logger.info("STEP 5: Evaluating Model")
    logger.info("=" * 80)
    
    evaluator = ModelEvaluator(model)
    test_array = test_df[['user_id', 'item_id', 'rating']].values
    metrics = evaluator.evaluate(test_array)
    
    logger.info(f"Test Set Performance:")
    logger.info(f"  - RMSE: {metrics['rmse']:.4f}")
    logger.info(f"  - MAE: {metrics['mae']:.4f}")
    
    # ========== STEP 6: Generate Recommendations ==========
    logger.info("\n" + "=" * 80)
    logger.info("STEP 6: Generating Recommendations")
    logger.info("=" * 80)
    
    # Create recommendation engine
    rec_engine = RecommendationEngine(model, user_mapping, item_mapping)
    
    # Get sample users
    sample_user_names = list(user_mapping.keys())[:args.sample_users]
    
    # Create rated items dictionary for filtering
    rated_items_dict = {}
    for user_name in sample_user_names:
        user_items = df_processed[df_processed['user_name'] == user_name]['item_name'].tolist()
        rated_items_dict[user_name] = user_items
    
    # Generate recommendations
    recommendations = rec_engine.recommend_batch(
        user_names=sample_user_names,
        n_recommendations=args.n_recommendations,
        exclude_rated=True,
        rated_items_dict=rated_items_dict
    )
    
    logger.info(f"Generated recommendations for {len(recommendations)} users")
    
    # Display sample recommendations
    for i, (user_name, recs) in enumerate(recommendations.items(), 1):
        logger.info(f"\nUser {i}: {user_name}")
        logger.info(f"  Top {min(3, len(recs))} recommendations:")
        for j, (beer_name, rating) in enumerate(recs[:3], 1):
            logger.info(f"    {j}. {beer_name} (predicted rating: {rating:.2f})")
    
    # ========== STEP 7: Save Model and Mappings ==========
    logger.info("\n" + "=" * 80)
    logger.info("STEP 7: Saving Model and Mappings")
    logger.info("=" * 80)
    
    # Prepare metadata
    metadata = {
        'dataset': args.data_path,
        'n_samples': len(df_encoded),
        'n_users': len(user_mapping),
        'n_items': len(item_mapping),
        'test_rmse': metrics['rmse'],
        'test_mae': metrics['mae'],
        'hyperparameters': {
            'n_factors': args.n_factors,
            'learning_rate': args.learning_rate,
            'reg_param': args.reg_param,
            'n_epochs': args.n_epochs
        }
    }
    
    # Save model
    model_path = os.path.join(args.output_dir, f"{args.model_name}.pkl")
    ModelPersistence.save_model(model, model_path, metadata)
    logger.info(f"Model saved to: {model_path}")
    
    # Save mappings
    mappings_path = os.path.join(args.output_dir, f"{args.model_name}_mappings.pkl")
    ModelPersistence.save_mappings(user_mapping, item_mapping, mappings_path)
    logger.info(f"Mappings saved to: {mappings_path}")
    
    # ========== STEP 8: Generate Visualizations ==========
    logger.info("\n" + "=" * 80)
    logger.info("STEP 8: Generating Visualizations")
    logger.info("=" * 80)
    
    # Plot training curve
    training_curve_path = os.path.join(args.output_dir, f"{args.model_name}_training_curve.png")
    Visualizer.plot_training_curve(training_history, save_path=training_curve_path)
    logger.info(f"Training curve saved to: {training_curve_path}")
    
    # Plot error distribution
    prediction_errors = evaluator.get_prediction_errors()
    error_dist_path = os.path.join(args.output_dir, f"{args.model_name}_error_distribution.png")
    Visualizer.plot_error_distribution(prediction_errors, save_path=error_dist_path)
    logger.info(f"Error distribution saved to: {error_dist_path}")
    
    # Plot rating distribution
    actual_ratings = test_array[:, 2]
    predicted_ratings = model.predict_all(test_array[:, 0].astype(int), test_array[:, 1].astype(int))
    predicted_ratings = np.clip(predicted_ratings, 1.0, 5.0)
    
    rating_dist_path = os.path.join(args.output_dir, f"{args.model_name}_rating_distribution.png")
    Visualizer.plot_rating_distribution(actual_ratings, predicted_ratings, save_path=rating_dist_path)
    logger.info(f"Rating distribution saved to: {rating_dist_path}")
    
    # ========== Final Summary ==========
    logger.info("\n" + "=" * 80)
    logger.info("PIPELINE COMPLETED SUCCESSFULLY")
    logger.info("=" * 80)
    logger.info(f"\nFinal Evaluation Metrics:")
    logger.info(f"  - Test RMSE: {metrics['rmse']:.4f}")
    logger.info(f"  - Test MAE: {metrics['mae']:.4f}")
    logger.info(f"\nAll outputs saved to: {args.output_dir}")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
