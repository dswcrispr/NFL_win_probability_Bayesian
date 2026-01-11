# NFL Win Probability Bayesian Analysis - Python Scripts

This directory contains production-ready Python scripts converted from the Jupyter notebook for NFL win probability prediction using Bayesian hierarchical modeling.

## Overview

The project implements hierarchical Bayesian logistic regression models to predict in-game NFL win probabilities based on game situation variables, team strengths, and home field advantages.

## Scripts

### 1. `data_processing.py`
Handles data acquisition, preprocessing, and preparation for modeling.

**Key Functions:**
- `download_nfl_data(years)`: Download play-by-play data from nflverse
- `preprocess_data(df, output_path)`: Clean and transform raw data
- `perform_eda(df)`: Generate exploratory data analysis statistics
- `prepare_train_test_split(df, test_size, random_state)`: Create train/test splits with feature normalization

**Usage Example:**
```python
from data_processing import download_nfl_data, preprocess_data, prepare_train_test_split

# Download data for 2022-2024 seasons
raw_data = download_nfl_data([2022, 2023, 2024])

# Preprocess and save
cleaned_data = preprocess_data(raw_data, output_path='pbp_cleaned_2224.csv')

# Prepare for modeling
train_df, test_df, scaler, team_to_idx, teams = prepare_train_test_split(cleaned_data)
```

**Output Files:**
- `pbp_cleaned_2224.csv`: Cleaned play-by-play data

---

### 2. `model_building.py`
Implements two hierarchical Bayesian models using NumPyro and JAX.

**Models Implemented:**

1. **Basic Model** (`hierarchical_logistic_regression`):
   - Fixed home field advantage effect (γ)
   - Team-specific random effects
   - Game situation fixed effects (β)

2. **Enhanced Model** (`team_specific_home_advantage_model`):
   - Team-specific home field advantages
   - Team strength parameters
   - Opponent effects
   - Game situation fixed effects (β)

**Key Functions:**
- `setup_jax_device(platform, num_devices)`: Configure GPU/CPU settings
- `train_basic_model(train_df, num_warmup, num_samples, save_path)`: Train basic model
- `train_enhanced_model(train_df, num_warmup, num_samples, save_path)`: Train enhanced model
- `run_inference(model, data, ...)`: Run MCMC sampling with NUTS
- `load_model_samples(file_path)`: Load saved posterior samples

**Usage Example:**
```python
from model_building import setup_jax_device, train_enhanced_model

# Setup GPU (or CPU if unavailable)
setup_jax_device(platform="gpu")

# Train enhanced model
mcmc, samples = train_enhanced_model(
    train_df,
    num_warmup=1000,
    num_samples=1000,
    save_path='enhanced_model_samples.pkl'
)
```

**Output Files:**
- `basic_model_samples.pkl`: Posterior samples from basic model
- `enhanced_model_samples.pkl`: Posterior samples from enhanced model

---

### 3. `evaluation.py`
Comprehensive model evaluation, visualization, and analysis tools.

**Key Functions:**

**Evaluation:**
- `evaluate_basic_model(samples, X_test, ...)`: Evaluate basic model performance
- `evaluate_enhanced_model(samples, X_test, ...)`: Evaluate enhanced model performance
- `plot_roc_curve(y_true, y_pred_proba, save_path)`: Generate ROC curves

**Parameter Analysis:**
- `analyze_fixed_effects(samples, feature_names, save_path)`: Visualize β coefficients
- `analyze_team_effects(samples, teams, save_path)`: Visualize team strengths
- `analyze_home_advantage(samples, teams, model_type, save_path)`: Visualize home advantages

**Scenario Prediction:**
- `predict_scenario_win_probability(samples, teams, scenario_raw, scaler, ...)`: Predict win probabilities for custom game scenarios

**Correlation Analysis:**
- `analyze_attendance_correlation(team_df, attendance_csv_path, save_path)`: Analyze home advantage vs attendance

**Usage Example:**
```python
from evaluation import evaluate_enhanced_model, predict_scenario_win_probability
import pickle

# Load trained model
with open('enhanced_model_samples.pkl', 'rb') as f:
    samples = pickle.load(f)

# Evaluate on test set
y_pred, metrics = evaluate_enhanced_model(
    samples, X_test, posteam_idx_test,
    home_team_idx_test, away_team_idx_test,
    is_home_test, y_test,
    save_results_path='evaluation_metrics.csv'
)

# Predict for a specific scenario
# Scenario: 10 mins left, -6 score diff, ball at own 70, 2nd & 10
scenario = [10.0, -6, 70, 0, 2, 10, -0.6]
home_res, away_res, ha_effect = predict_scenario_win_probability(
    samples, teams, scenario, scaler,
    model_type='enhanced', save_prefix='scenario_analysis'
)
```

**Output Files:**
- `evaluation_metrics.csv`: Performance metrics
- `roc_curve.png`: ROC curve visualization
- `fixed_effects.png`: Fixed effect posteriors
- `team_effects.png`: Team strength estimates
- `home_advantage.png`: Home field advantage estimates
- `scenario_analysis_*.png`: Scenario prediction visualizations

---

## Complete Pipeline Example

```python
import logging
from data_processing import download_nfl_data, preprocess_data, prepare_train_test_split
from model_building import setup_jax_device, train_enhanced_model
from evaluation import evaluate_enhanced_model, plot_roc_curve, analyze_team_effects

# Configure logging
logging.basicConfig(level=logging.INFO)

# Step 1: Data Processing
print("Step 1: Downloading and preprocessing data...")
raw_data = download_nfl_data([2022, 2023, 2024])
cleaned_data = preprocess_data(raw_data, output_path='pbp_cleaned_2224.csv')
train_df, test_df, scaler, team_to_idx, teams = prepare_train_test_split(cleaned_data)

# Step 2: Model Training
print("Step 2: Training enhanced Bayesian model...")
setup_jax_device(platform="gpu")
mcmc, samples = train_enhanced_model(
    train_df,
    num_warmup=1000,
    num_samples=1000,
    save_path='enhanced_model_samples.pkl'
)

# Step 3: Evaluation
print("Step 3: Evaluating model performance...")
feature_cols = ['minutes_remaining', 'score_differential_post', 'adj_yardline',
                'yards_gained', 'down', 'ydstogo', 'score_min']

X_test = test_df[feature_cols].values
y_test = test_df['win'].values
posteam_idx_test = test_df['posteam_idx'].values
home_team_idx_test = test_df['home_team_idx'].values
away_team_idx_test = test_df['away_team_idx'].values
is_home_test = test_df['is_home'].values

y_pred, metrics = evaluate_enhanced_model(
    samples, X_test, posteam_idx_test,
    home_team_idx_test, away_team_idx_test,
    is_home_test, y_test,
    save_results_path='evaluation_metrics.csv'
)

plot_roc_curve(y_test, y_pred, save_path='roc_curve.png')
team_df = analyze_team_effects(samples, teams, save_path='team_effects.png')

print("Pipeline completed successfully!")
```

---

## Features Removed from Notebook

The following were excluded as they are visualization/markdown content:
- Markdown cells with explanations
- Interactive notebook-specific code (e.g., `InteractiveShell.ast_node_interactivity`)
- Google Colab mounting and navigation code
- Direct matplotlib `plt.show()` calls in analysis functions (replaced with `plt.close()` and file saving)
- EDA boxplot visualizations (can be added as separate visualization functions if needed)

---

## Key Improvements Over Notebook

1. **Type Hints**: All functions include type annotations for better code clarity
2. **Docstrings**: Comprehensive Google-style docstrings for all functions
3. **Error Handling**: Try-except blocks and validation for common errors
4. **Logging**: Structured logging instead of print statements
5. **Modularity**: Functions are reusable and composable
6. **File I/O**: Automatic saving of results with configurable paths
7. **Reproducibility**: Consistent random seeds and saved artifacts

---

## Dependencies

```python
pandas
numpy
scikit-learn
matplotlib
seaborn
jax
jaxlib  # with CUDA support for GPU
numpyro
arviz
scipy
```

Install with:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn jax jaxlib numpyro arviz scipy
```

For GPU support, follow [JAX installation guide](https://github.com/google/jax#installation).

---

## Model Comparison

| Metric | Basic Model | Enhanced Model |
|--------|-------------|----------------|
| Accuracy | ~0.733 | ~0.731 |
| AUC | ~0.816 | ~0.818 |
| Brier Score | ~0.176 | ~0.176 |
| Home Advantage | Fixed (γ) | Team-specific (γᵢ) |
| Complexity | Lower | Higher |

The enhanced model provides team-specific insights despite similar performance.

---

## Citation

If using this code for research or publication, please reference:
- Original paper: "Hierarchical Bayesian Modeling of In-Play NFL win probability.pdf"
- Data source: [nflverse](https://github.com/nflverse/nflverse-data)

---

## Notes

- The scripts are designed to run independently but can be composed together
- All functions include comprehensive error handling and logging
- GPU is recommended for MCMC sampling (significant speedup)
- Default MCMC settings: 1000 warmup + 1000 samples; increase for production
- Attendance correlation analysis requires external CSV: `nfl_3yr_attendance_fill_rate.csv`

---

## Contact

For questions or issues with these scripts, please refer to the project documentation or create an issue in the repository.
