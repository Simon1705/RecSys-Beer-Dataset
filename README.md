# Beer Recommendation System using Funk-SVD

A model-based collaborative filtering system that implements the Funk-SVD (Singular Value Decomposition) algorithm to recommend beers to users based on the Beer Reviews from Beer Advocate dataset containing 1.5 million reviews.

## Overview

This system uses matrix factorization to learn latent factors representing user preferences and beer characteristics. By decomposing the user-item rating matrix into lower-dimensional matrices, the model can predict ratings for beers that users haven't tried yet and generate personalized recommendations.

### Key Features

- **Funk-SVD Algorithm**: Implementation of Simon Funk's SVD variant with bias terms
- **Stochastic Gradient Descent**: Efficient training using SGD optimization
- **Comprehensive Evaluation**: RMSE and MAE metrics on test set
- **Personalized Recommendations**: Generate top-N beer recommendations for any user
- **Model Persistence**: Save and load trained models for reuse
- **Visualization Tools**: Training curves, error distributions, and rating analysis
- **Modular Architecture**: Clean separation of concerns for easy extension

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd beer-recommendation-funk-svd
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Verify installation:
```bash
python -c "import numpy, pandas, matplotlib, seaborn, sklearn; print('All dependencies installed successfully')"
```

## Dataset

This system is designed to work with the **Beer Reviews from Beer Advocate** dataset. The dataset should be a CSV file containing at least the following columns:

- `review_profilename`: User identifier
- `beer_name`: Beer identifier
- `review_overall`: Rating (1-5 scale)

Place your dataset in the `data/` directory.

## Usage

### Basic Usage

Train a model with default hyperparameters:

```bash
python main.py --data_path data/beer_reviews.csv
```

### Custom Hyperparameters

Train with custom hyperparameters:

```bash
python main.py \
    --data_path data/beer_reviews.csv \
    --n_factors 100 \
    --learning_rate 0.01 \
    --reg_param 0.02 \
    --n_epochs 30 \
    --test_ratio 0.2
```

### Full Example with All Options

```bash
python main.py \
    --data_path data/beer_reviews.csv \
    --n_factors 50 \
    --learning_rate 0.005 \
    --reg_param 0.02 \
    --n_epochs 20 \
    --test_ratio 0.2 \
    --random_state 42 \
    --output_dir outputs \
    --model_name my_beer_model \
    --n_recommendations 10 \
    --sample_users 5 \
    --log_level INFO \
    --verbose
```

### Command Line Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--data_path` | str | **required** | Path to the Beer Reviews CSV file |
| `--n_factors` | int | 50 | Number of latent factors (k) |
| `--learning_rate` | float | 0.005 | Learning rate for SGD (α) |
| `--reg_param` | float | 0.02 | Regularization parameter (λ) |
| `--n_epochs` | int | 20 | Number of training epochs |
| `--test_ratio` | float | 0.2 | Ratio of data for testing |
| `--random_state` | int | 42 | Random seed for reproducibility |
| `--output_dir` | str | outputs | Directory to save outputs |
| `--model_name` | str | funk_svd_model | Name for saved model files |
| `--n_recommendations` | int | 10 | Number of recommendations per user |
| `--sample_users` | int | 5 | Number of sample users for demo |
| `--log_level` | str | INFO | Logging level (DEBUG/INFO/WARNING/ERROR) |
| `--verbose` | flag | False | Enable verbose training output |

## Hyperparameter Tuning

### Recommended Starting Points

Based on the design and typical collaborative filtering scenarios:

| Hyperparameter | Recommended Range | Default | Notes |
|----------------|-------------------|---------|-------|
| `n_factors` | 20-100 | 50 | Higher values capture more patterns but risk overfitting |
| `learning_rate` | 0.001-0.01 | 0.005 | Too high causes instability, too low slows convergence |
| `reg_param` | 0.01-0.05 | 0.02 | Increase if overfitting, decrease if underfitting |
| `n_epochs` | 10-50 | 20 | Monitor training curve to avoid over/underfitting |

### Tuning Guidelines

1. **Start with defaults**: Run with default hyperparameters to establish a baseline
2. **Adjust n_factors**: 
   - Increase if model underfits (high training and test error)
   - Decrease if model overfits (low training error, high test error)
3. **Tune learning_rate**:
   - Increase if convergence is too slow
   - Decrease if training is unstable or diverges
4. **Adjust reg_param**:
   - Increase if test error is much higher than training error (overfitting)
   - Decrease if both errors are high (underfitting)
5. **Set n_epochs**:
   - Monitor the training curve visualization
   - Stop when test error plateaus or starts increasing

### Grid Search Example

For systematic hyperparameter search, modify the notebook `notebooks/demo.ipynb` to iterate over parameter combinations:

```python
param_grid = {
    'n_factors': [20, 50, 100],
    'learning_rate': [0.001, 0.005, 0.01],
    'reg_param': [0.01, 0.02, 0.05]
}
```

## Expected Performance

### Metrics

With the full Beer Advocate dataset (1.5M reviews):

- **Target RMSE**: < 0.50 on test set
- **Target MAE**: < 0.40 on test set
- **Baseline (global mean)**: RMSE ≈ 0.70-0.80

### Training Time

Approximate training times (CPU, single core):

| Dataset Size | n_factors=50 | n_factors=100 |
|--------------|--------------|---------------|
| 100K reviews | 30-60 seconds | 1-2 minutes |
| 500K reviews | 3-5 minutes | 5-10 minutes |
| 1.5M reviews | 8-15 minutes | 15-30 minutes |

*Note: Times vary based on hardware. GPU acceleration is not implemented.*

### Memory Usage

Approximate memory requirements:

- **50K users, 50K items, k=50**: ~200-300 MB
- **100K users, 100K items, k=100**: ~800 MB - 1 GB

## Project Structure

```
beer-recommendation-funk-svd/
├── data/                          # Dataset directory
│   └── .gitkeep
├── models/                        # Saved models directory
│   └── .gitkeep
├── outputs/                       # Output files (plots, results)
├── src/                          # Source code
│   ├── __init__.py
│   ├── config.py                 # Configuration and constants
│   ├── data_loader.py            # Data loading and preprocessing
│   ├── train_test_splitter.py   # Train/test split logic
│   ├── funk_svd.py               # Core Funk-SVD algorithm
│   ├── model_trainer.py          # Training orchestration
│   ├── model_evaluator.py        # Evaluation metrics
│   ├── recommendation_engine.py  # Recommendation generation
│   ├── model_persistence.py      # Save/load functionality
│   └── visualizer.py             # Visualization tools
├── tests/                        # Unit and integration tests
│   ├── __init__.py
│   ├── test_data_loader.py
│   ├── test_funk_svd.py
│   ├── test_evaluator.py
│   ├── test_recommendation_engine.py
│   ├── test_model_persistence.py
│   └── test_integration.py
├── notebooks/                    # Jupyter notebooks
│   └── demo.ipynb               # Interactive demonstration
├── main.py                       # Main pipeline script
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## Algorithm Details

### Funk-SVD Formula

The prediction for user `u` and item `i` is computed as:

```
r̂_ui = μ + b_u + b_i + P_u · Q_i^T
```

Where:
- `μ`: Global mean rating
- `b_u`: User bias
- `b_i`: Item bias
- `P_u`: User latent factor vector (k dimensions)
- `Q_i`: Item latent factor vector (k dimensions)

### Training Process

The model uses Stochastic Gradient Descent (SGD) to minimize the prediction error:

```
For each rating r_ui in training set:
    1. Compute prediction: r̂_ui
    2. Compute error: e_ui = r_ui - r̂_ui
    3. Update parameters:
       - P_u ← P_u + α(e_ui · Q_i - λ · P_u)
       - Q_i ← Q_i + α(e_ui · P_u - λ · Q_i)
       - b_u ← b_u + α(e_ui - λ · b_u)
       - b_i ← b_i + α(e_ui - λ · b_i)
```

Where:
- `α`: Learning rate
- `λ`: Regularization parameter

## Output Files

After running the pipeline, the following files are generated in the output directory:

1. **Model Files**:
   - `<model_name>.pkl`: Serialized model with all parameters
   - `<model_name>_mappings.pkl`: User and item ID mappings

2. **Visualizations**:
   - `<model_name>_training_curve.png`: RMSE vs epochs
   - `<model_name>_error_distribution.png`: Histogram of prediction errors
   - `<model_name>_rating_distribution.png`: Actual vs predicted ratings

## Using Saved Models

### Loading a Trained Model

```python
from src.model_persistence import ModelPersistence
from src.recommendation_engine import RecommendationEngine

# Load model and mappings
model, metadata = ModelPersistence.load_model('outputs/funk_svd_model.pkl')
user_mapping, item_mapping = ModelPersistence.load_mappings('outputs/funk_svd_model_mappings.pkl')

# Create recommendation engine
rec_engine = RecommendationEngine(model, user_mapping, item_mapping)

# Generate recommendations
recommendations = rec_engine.recommend_for_user(
    user_name='john_doe',
    n_recommendations=10,
    exclude_rated=True,
    rated_items=['Beer A', 'Beer B']
)

# Display recommendations
for beer_name, predicted_rating in recommendations:
    print(f"{beer_name}: {predicted_rating:.2f}")
```

## Testing

Run the test suite to verify the implementation:

```bash
# Run all tests
pytest tests/

# Run specific test file
pytest tests/test_funk_svd.py

# Run with verbose output
pytest tests/ -v

# Run with coverage report
pytest tests/ --cov=src --cov-report=html
```

## Interactive Demo

Explore the system interactively using the Jupyter notebook:

```bash
jupyter notebook notebooks/demo.ipynb
```

The demo notebook includes:
- Step-by-step pipeline walkthrough
- Visualization examples
- Hyperparameter tuning demonstration
- Sample recommendation generation

## Troubleshooting

### Common Issues

1. **Memory Error during training**:
   - Reduce `n_factors`
   - Use a subset of the dataset
   - Increase system RAM

2. **Training diverges (RMSE increases)**:
   - Decrease `learning_rate`
   - Increase `reg_param`
   - Check for data quality issues

3. **Poor test performance**:
   - Increase `n_epochs`
   - Tune hyperparameters
   - Check for data leakage in train/test split

4. **Slow training**:
   - Decrease `n_factors`
   - Reduce `n_epochs`
   - Use a smaller dataset for experimentation

## References

### Papers and Articles

1. **Funk, S. (2006)**. "Netflix Update: Try This at Home"
   - Original blog post introducing the Funk-SVD algorithm
   - URL: https://sifter.org/~simon/journal/20061211.html

2. **Koren, Y., Bell, R., & Volinsky, C. (2009)**. "Matrix Factorization Techniques for Recommender Systems"
   - IEEE Computer, 42(8), 30-37
   - Comprehensive overview of matrix factorization methods

3. **Ricci, F., Rokach, L., & Shapira, B. (2015)**. "Recommender Systems Handbook" (2nd ed.)
   - Springer
   - Comprehensive reference on recommender systems

### Additional Resources

- **Collaborative Filtering Tutorial**: https://developers.google.com/machine-learning/recommendation/collaborative/basics
- **Matrix Factorization Explained**: https://datajobs.com/data-science-repo/Recommender-Systems-[Netflix].pdf
- **Beer Advocate Dataset**: https://www.kaggle.com/datasets/rdoume/beerreviews

## Contributing

Contributions are welcome! Areas for improvement:

- Implement implicit feedback support
- Add GPU acceleration with CuPy
- Implement additional evaluation metrics (Precision@K, NDCG)
- Add cold-start handling strategies
- Implement online learning capabilities

## License

This project is provided as-is for educational and research purposes.

## Acknowledgments

- Simon Funk for the original SVD algorithm
- Beer Advocate for the dataset
- The collaborative filtering research community

---

**Author**: Beer Recommendation System Team  
**Version**: 1.0.0  
**Last Updated**: 2025
