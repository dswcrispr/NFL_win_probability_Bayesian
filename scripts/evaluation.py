"""
NFL Win Probability Model Evaluation Module

This module provides evaluation metrics, visualizations, and analysis tools
for the Bayesian win probability models.

Features:
- Model performance metrics (accuracy, AUC, Brier score, etc.)
- Scenario-based win probability predictions
- Team performance analysis
- Parameter visualization
- Home advantage vs attendance correlation analysis

Author: NFL Win Probability Project
"""

import logging
from typing import Dict, Tuple, List, Optional
import pandas as pd
import numpy as np
import jax
import jax.numpy as jnp
from sklearn.metrics import (
    brier_score_loss, log_loss, roc_auc_score,
    confusion_matrix, roc_curve, auc
)
from sklearn.preprocessing import StandardScaler
from scipy.stats import kendalltau
import matplotlib.pyplot as plt
import seaborn as sns

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def evaluate_basic_model(
    samples: Dict[str, jnp.ndarray],
    X_test: np.ndarray,
    Z_test: np.ndarray,
    posteam_idx_test: np.ndarray,
    y_test: np.ndarray,
    save_results_path: Optional[str] = None
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Evaluate the basic model (fixed home advantage) on test data.

    Args:
        samples: Posterior samples from trained model
        X_test: Test feature matrix
        Z_test: Test home indicator matrix
        posteam_idx_test: Test team indices
        y_test: Test outcomes
        save_results_path: Optional path to save results CSV

    Returns:
        Tuple of (predicted probabilities, metrics dictionary)
    """
    logger.info("Evaluating basic model on test data")

    # Get posterior mean for parameters
    beta_mean = jnp.mean(samples['beta'], axis=0)
    gamma_mean = jnp.mean(samples['gamma'], axis=0)
    team_effect_mean = jnp.mean(samples['team_effect'], axis=0)

    # Calculate predictions
    fixed_effects = jnp.dot(X_test, beta_mean)
    home_advantage = jnp.dot(Z_test, gamma_mean)
    team_contributions = team_effect_mean[posteam_idx_test]

    logits = fixed_effects + home_advantage + team_contributions
    y_pred_proba = jax.nn.sigmoid(logits)
    y_pred = (y_pred_proba > 0.5).astype(int)

    # Calculate metrics
    brier = brier_score_loss(y_test, y_pred_proba)
    logloss = log_loss(y_test, y_pred_proba)
    auc_score = roc_auc_score(y_test, y_pred_proba)

    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    accuracy = (tp + tn) / (tp + tn + fp + fn)

    metrics = {
        'accuracy': float(accuracy),
        'auc': float(auc_score),
        'brier': float(brier),
        'logloss': float(logloss),
        'true_negatives': int(tn),
        'false_positives': int(fp),
        'false_negatives': int(fn),
        'true_positives': int(tp)
    }

    logger.info("Basic Model Evaluation Results:")
    logger.info(f"  Accuracy: {accuracy:.4f}")
    logger.info(f"  AUC: {auc_score:.4f}")
    logger.info(f"  Brier Score: {brier:.4f}")
    logger.info(f"  Log Loss: {logloss:.4f}")
    logger.info(f"  Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")

    # Save results if path provided
    if save_results_path:
        results_df = pd.DataFrame([metrics])
        results_df.to_csv(save_results_path, index=False)
        logger.info(f"Saved evaluation results to {save_results_path}")

    return np.array(y_pred_proba), metrics


def evaluate_enhanced_model(
    samples: Dict[str, jnp.ndarray],
    X_test: np.ndarray,
    posteam_idx_test: np.ndarray,
    home_team_idx_test: np.ndarray,
    away_team_idx_test: np.ndarray,
    is_home_test: np.ndarray,
    y_test: np.ndarray,
    save_results_path: Optional[str] = None
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Evaluate the enhanced model (team-specific home advantage) on test data.

    Args:
        samples: Posterior samples from trained model
        X_test: Test feature matrix
        posteam_idx_test: Test possession team indices
        home_team_idx_test: Test home team indices
        away_team_idx_test: Test away team indices
        is_home_test: Test home indicator
        y_test: Test outcomes
        save_results_path: Optional path to save results CSV

    Returns:
        Tuple of (predicted probabilities, metrics dictionary)
    """
    logger.info("Evaluating enhanced model on test data")

    # Get posterior mean for parameters
    beta_mean = jnp.mean(samples['beta'], axis=0)
    team_effect_mean = jnp.mean(samples['team_effect'], axis=0)
    home_advantage_mean = jnp.mean(samples['home_advantage'], axis=0)

    # Calculate predictions
    game_situation = jnp.dot(X_test, beta_mean)
    team_contribution = team_effect_mean[posteam_idx_test]
    home_advantage_effect = is_home_test * home_advantage_mean[posteam_idx_test]

    # Calculate opponent effect
    opponent_idx = jnp.where(is_home_test, away_team_idx_test, home_team_idx_test)
    opponent_effect = -team_effect_mean[opponent_idx]

    # Final logits
    logits = game_situation + team_contribution + home_advantage_effect + opponent_effect
    y_pred_proba = jax.nn.sigmoid(logits)
    y_pred = (y_pred_proba > 0.5).astype(int)

    # Calculate metrics
    brier = brier_score_loss(y_test, y_pred_proba)
    logloss = log_loss(y_test, y_pred_proba)
    auc_score = roc_auc_score(y_test, y_pred_proba)

    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    accuracy = (tp + tn) / (tp + tn + fp + fn)

    metrics = {
        'accuracy': float(accuracy),
        'auc': float(auc_score),
        'brier': float(brier),
        'logloss': float(logloss),
        'true_negatives': int(tn),
        'false_positives': int(fp),
        'false_negatives': int(fn),
        'true_positives': int(tp)
    }

    logger.info("Enhanced Model Evaluation Results:")
    logger.info(f"  Accuracy: {accuracy:.4f}")
    logger.info(f"  AUC: {auc_score:.4f}")
    logger.info(f"  Brier Score: {brier:.4f}")
    logger.info(f"  Log Loss: {logloss:.4f}")
    logger.info(f"  Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")

    # Save results if path provided
    if save_results_path:
        results_df = pd.DataFrame([metrics])
        results_df.to_csv(save_results_path, index=False)
        logger.info(f"Saved evaluation results to {save_results_path}")

    return np.array(y_pred_proba), metrics


def plot_roc_curve(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    save_path: Optional[str] = None
) -> None:
    """
    Plot and save ROC curve.

    Args:
        y_true: True binary labels
        y_pred_proba: Predicted probabilities
        save_path: Path to save figure (e.g., 'roc_curve.png')
    """
    logger.info("Generating ROC curve")

    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 8))
    plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC Curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved ROC curve to {save_path}")

    plt.close()


def analyze_fixed_effects(
    samples: Dict[str, jnp.ndarray],
    feature_names: List[str],
    save_path: Optional[str] = None
) -> pd.DataFrame:
    """
    Analyze and visualize fixed effect parameters.

    Args:
        samples: Posterior samples
        feature_names: Names of features corresponding to beta coefficients
        save_path: Path to save figure (e.g., 'fixed_effects.png')

    Returns:
        DataFrame with summary statistics for each parameter
    """
    logger.info("Analyzing fixed effects")

    beta_samples = samples['beta']

    # Create summary statistics
    summary_stats = []
    for i, name in enumerate(feature_names):
        stats = {
            'feature': name,
            'mean': float(jnp.mean(beta_samples[:, i])),
            'std': float(jnp.std(beta_samples[:, i])),
            'median': float(jnp.median(beta_samples[:, i])),
            'ci_2.5': float(jnp.percentile(beta_samples[:, i], 2.5)),
            'ci_97.5': float(jnp.percentile(beta_samples[:, i], 97.5))
        }
        summary_stats.append(stats)

    summary_df = pd.DataFrame(summary_stats)

    # Visualize fixed effects
    plt.figure(figsize=(12, 9))
    for i, name in enumerate(feature_names):
        plt.subplot(4, 2, i + 1)
        sns.kdeplot(beta_samples[:, i], fill=True)
        plt.axvline(0, color='r', linestyle='--', alpha=0.7)
        plt.title(f'{name}')
        plt.xlabel('Effect Size')
        plt.ylabel('Density')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved fixed effects plot to {save_path}")

    plt.close()

    return summary_df


def analyze_team_effects(
    samples: Dict[str, jnp.ndarray],
    teams: List[str],
    save_path: Optional[str] = None
) -> pd.DataFrame:
    """
    Analyze and visualize team-specific effects.

    Args:
        samples: Posterior samples containing 'team_effect'
        teams: List of team names
        save_path: Path to save figure (e.g., 'team_effects.png')

    Returns:
        DataFrame with team effect statistics
    """
    logger.info("Analyzing team effects")

    team_effect_samples = samples['team_effect']

    # Calculate statistics
    team_effect_means = jnp.mean(team_effect_samples, axis=0)
    team_effect_lower = jnp.percentile(team_effect_samples, 2.5, axis=0)
    team_effect_upper = jnp.percentile(team_effect_samples, 97.5, axis=0)

    # Create DataFrame
    team_df = pd.DataFrame({
        'team': teams,
        'team_effect_mean': team_effect_means,
        'team_effect_lower': team_effect_lower,
        'team_effect_upper': team_effect_upper
    })

    # Sort by effect size
    team_df_sorted = team_df.sort_values('team_effect_mean', ascending=False).reset_index(drop=True)

    # Plot
    plt.figure(figsize=(14, 10))
    plt.errorbar(
        team_df_sorted['team_effect_mean'],
        team_df_sorted['team'],
        xerr=[
            team_df_sorted['team_effect_mean'] - team_df_sorted['team_effect_lower'],
            team_df_sorted['team_effect_upper'] - team_df_sorted['team_effect_mean']
        ],
        fmt='o',
        capsize=5,
        markersize=6
    )
    plt.axvline(0, color='r', linestyle='--', alpha=0.7)
    plt.title('Team Effects (Overall Team Strength)', fontsize=14)
    plt.xlabel('Effect Size', fontsize=12)
    plt.ylabel('Team', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved team effects plot to {save_path}")

    plt.close()

    return team_df_sorted


def analyze_home_advantage(
    samples: Dict[str, jnp.ndarray],
    teams: List[str],
    model_type: str = 'enhanced',
    save_path: Optional[str] = None
) -> pd.DataFrame:
    """
    Analyze home field advantage effects.

    Args:
        samples: Posterior samples
        teams: List of team names
        model_type: 'basic' for fixed effect or 'enhanced' for team-specific
        save_path: Path to save figure (e.g., 'home_advantage.png')

    Returns:
        DataFrame with home advantage statistics
    """
    logger.info(f"Analyzing home advantage ({model_type} model)")

    if model_type == 'basic':
        # Fixed home advantage
        gamma_samples = samples['gamma'][:, 0]
        mean_adv = float(jnp.mean(gamma_samples))
        lower_adv = float(jnp.percentile(gamma_samples, 2.5))
        upper_adv = float(jnp.percentile(gamma_samples, 97.5))

        plt.figure(figsize=(8, 4))
        sns.kdeplot(gamma_samples, fill=True)
        plt.axvline(0, color='r', linestyle='--', alpha=0.7)
        plt.axvline(mean_adv, color='blue', linestyle='-', alpha=0.7, label=f'Mean: {mean_adv:.3f}')
        plt.title('Home Field Advantage Effect (Fixed)', fontsize=14)
        plt.xlabel('Effect Size', fontsize=12)
        plt.ylabel('Density', fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        result_df = pd.DataFrame([{
            'model': 'basic',
            'home_advantage_mean': mean_adv,
            'home_advantage_lower': lower_adv,
            'home_advantage_upper': upper_adv
        }])

    else:  # enhanced model with team-specific home advantages
        home_adv_samples = samples['home_advantage']
        home_adv_means = jnp.mean(home_adv_samples, axis=0)
        home_adv_lower = jnp.percentile(home_adv_samples, 2.5, axis=0)
        home_adv_upper = jnp.percentile(home_adv_samples, 97.5, axis=0)

        result_df = pd.DataFrame({
            'team': teams,
            'home_advantage_mean': home_adv_means,
            'home_advantage_lower': home_adv_lower,
            'home_advantage_upper': home_adv_upper
        })

        result_df_sorted = result_df.sort_values('home_advantage_mean', ascending=False).reset_index(drop=True)

        # Plot
        plt.figure(figsize=(14, 10))
        plt.errorbar(
            result_df_sorted['home_advantage_mean'],
            result_df_sorted['team'],
            xerr=[
                result_df_sorted['home_advantage_mean'] - result_df_sorted['home_advantage_lower'],
                result_df_sorted['home_advantage_upper'] - result_df_sorted['home_advantage_mean']
            ],
            fmt='o',
            capsize=5,
            markersize=6
        )
        plt.axvline(0, color='r', linestyle='--', alpha=0.7)
        plt.title('Team-Specific Home Field Advantage', fontsize=14)
        plt.xlabel('Home Advantage Effect', fontsize=12)
        plt.ylabel('Team', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        result_df = result_df_sorted

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved home advantage plot to {save_path}")

    plt.close()

    return result_df


def predict_scenario_win_probability(
    samples: Dict[str, jnp.ndarray],
    teams: List[str],
    scenario_raw: List[float],
    scaler: StandardScaler,
    model_type: str = 'enhanced',
    top_n: int = 10,
    save_prefix: Optional[str] = None
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Predict win probabilities for all teams in a specific game scenario.

    Args:
        samples: Posterior samples from trained model
        teams: List of team names
        scenario_raw: Raw scenario values [minutes_remaining, score_diff, adj_yardline,
                      yards_gained, down, ydstogo, score_min]
        scaler: Fitted StandardScaler for feature normalization
        model_type: 'basic' or 'enhanced'
        top_n: Number of top teams to visualize
        save_prefix: Prefix for saved figure filenames

    Returns:
        Tuple of (home_results, away_results, home_advantage_effect)
    """
    logger.info(f"Predicting win probabilities for scenario: {scenario_raw}")

    # Normalize the scenario
    scenario = scaler.transform([scenario_raw])[0]
    X_new = jnp.array([scenario])

    # Extract posterior means
    beta = jnp.mean(samples['beta'], axis=0)
    team_effect = jnp.mean(samples['team_effect'], axis=0)

    # Calculate game situation component (same for all teams)
    game_situation = jnp.dot(X_new, beta)[0]

    home_probs = []
    away_probs = []

    for team_idx, team in enumerate(teams):
        if model_type == 'enhanced':
            home_advantage = jnp.mean(samples['home_advantage'], axis=0)
            # Home scenario
            home_logit = game_situation + team_effect[team_idx] + home_advantage[team_idx]
        else:  # basic model
            gamma = jnp.mean(samples['gamma'], axis=0)[0]
            home_logit = game_situation + team_effect[team_idx] + gamma

        home_prob = float(jax.nn.sigmoid(home_logit))

        # Away scenario
        away_logit = game_situation + team_effect[team_idx]
        away_prob = float(jax.nn.sigmoid(away_logit))

        home_probs.append({'team': team, 'win_prob': home_prob})
        away_probs.append({'team': team, 'win_prob': away_prob})

    # Convert to DataFrames
    home_df = pd.DataFrame(home_probs).sort_values('win_prob', ascending=False).reset_index(drop=True)
    away_df = pd.DataFrame(away_probs).sort_values('win_prob', ascending=False).reset_index(drop=True)

    # Calculate home advantage effect
    home_advantage_df = pd.merge(home_df, away_df, on='team', suffixes=('_home', '_away'))
    home_advantage_df['home_advantage'] = home_advantage_df['win_prob_home'] - home_advantage_df['win_prob_away']
    home_advantage_df = home_advantage_df.sort_values('home_advantage', ascending=False).reset_index(drop=True)

    # Visualizations
    scenario_str = f"[{', '.join(map(str, scenario_raw))}]"

    # Plot home team probabilities
    plt.figure(figsize=(14, 8))
    plt.barh(home_df.head(top_n)['team'], home_df.head(top_n)['win_prob'], color='blue', alpha=0.7)
    plt.axvline(0.5, color='r', linestyle='--')
    plt.xlim(0, 1)
    plt.xlabel('Win Probability', fontsize=12)
    plt.ylabel('Team (Possession & Home)', fontsize=12)
    plt.title(f'Top {top_n} Teams - Win Probability as Home Team\nScenario: {scenario_str}', fontsize=13)
    plt.grid(True, axis='x', alpha=0.3)
    plt.tight_layout()
    if save_prefix:
        plt.savefig(f'{save_prefix}_home_possession.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Plot away team probabilities
    plt.figure(figsize=(14, 8))
    plt.barh(away_df.head(top_n)['team'], away_df.head(top_n)['win_prob'], color='green', alpha=0.7)
    plt.axvline(0.5, color='r', linestyle='--')
    plt.xlim(0, 1)
    plt.xlabel('Win Probability', fontsize=12)
    plt.ylabel('Team (Possession & Away)', fontsize=12)
    plt.title(f'Top {top_n} Teams - Win Probability as Away Team\nScenario: {scenario_str}', fontsize=13)
    plt.grid(True, axis='x', alpha=0.3)
    plt.tight_layout()
    if save_prefix:
        plt.savefig(f'{save_prefix}_away_possession.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Plot home advantage effect
    plt.figure(figsize=(14, 8))
    plt.barh(home_advantage_df.head(top_n)['team'],
             home_advantage_df.head(top_n)['home_advantage'],
             color='purple', alpha=0.7)
    plt.axvline(0, color='black', linestyle='-')
    plt.xlabel('Home Advantage Effect (Δ Win Probability)', fontsize=12)
    plt.ylabel('Team', fontsize=12)
    plt.title(f'Top {top_n} Teams - Home Field Advantage Effect\nScenario: {scenario_str}', fontsize=13)
    plt.grid(True, axis='x', alpha=0.3)
    plt.tight_layout()
    if save_prefix:
        plt.savefig(f'{save_prefix}_home_advantage_effect.png', dpi=300, bbox_inches='tight')
    plt.close()

    logger.info(f"Generated scenario predictions for {len(teams)} teams")

    return home_df, away_df, home_advantage_df


def analyze_attendance_correlation(
    team_df: pd.DataFrame,
    attendance_csv_path: str,
    save_path: Optional[str] = None
) -> Tuple[float, float, pd.DataFrame]:
    """
    Analyze correlation between home field advantage and fan attendance.

    Args:
        team_df: DataFrame with team names and home_advantage_mean column
        attendance_csv_path: Path to CSV with columns ['team', 'avg_home_attendance_3yr']
        save_path: Path to save correlation plot

    Returns:
        Tuple of (kendall_tau, p_value, merged_data)

    Raises:
        FileNotFoundError: If attendance CSV not found
        ValueError: If required columns are missing
    """
    logger.info(f"Analyzing attendance correlation from {attendance_csv_path}")

    try:
        attendance_data = pd.read_csv(attendance_csv_path)
    except FileNotFoundError:
        logger.error(f"Attendance data file not found: {attendance_csv_path}")
        raise

    # Validate columns
    required_cols = ['team', 'avg_home_attendance_3yr']
    if not all(col in attendance_data.columns for col in required_cols):
        raise ValueError(f"Attendance CSV must contain columns: {required_cols}")

    # Create rankings
    attendance_data['at_rank'] = attendance_data['avg_home_attendance_3yr'].rank(ascending=False)

    # Prepare home advantage data
    home_advantage = team_df[['team', 'home_advantage_mean']].copy()
    home_advantage['adv_rank'] = home_advantage['home_advantage_mean'].rank(ascending=False)
    home_advantage = home_advantage.sort_values('adv_rank').reset_index(drop=True)

    # Merge datasets
    merged_data = pd.merge(home_advantage, attendance_data, on='team', how='inner')

    if len(merged_data) == 0:
        raise ValueError("No matching teams found between datasets")

    # Calculate Kendall tau correlation
    tau, p_value = kendalltau(merged_data['adv_rank'], merged_data['at_rank'])

    logger.info(f"Kendall's tau: {tau:.3f}, p-value: {p_value:.3f}")

    # Visualize
    plt.figure(figsize=(12, 8))
    sns.scatterplot(data=merged_data, x='at_rank', y='adv_rank', s=100, alpha=0.7)

    # Add team labels
    for _, row in merged_data.iterrows():
        plt.annotate(
            row['team'],
            (row['at_rank'], row['adv_rank']),
            xytext=(5, 5),
            textcoords='offset points',
            fontsize=9
        )

    # Add trend line
    sns.regplot(
        data=merged_data,
        x='at_rank',
        y='adv_rank',
        scatter=False,
        ci=None,
        line_kws={"color": "red", "linewidth": 2}
    )

    plt.title(
        f'Home Field Advantage vs Attendance Rankings\nKendall τ = {tau:.3f}, p = {p_value:.3f}',
        fontsize=14
    )
    plt.xlabel('Attendance Ranking (1 = Highest)', fontsize=12)
    plt.ylabel('Home Advantage Ranking (1 = Strongest)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)

    # Perfect correlation line
    plt.plot([1, len(merged_data)], [1, len(merged_data)], 'k--', alpha=0.3, label='Perfect correlation')
    plt.legend()

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved correlation plot to {save_path}")

    plt.close()

    return tau, p_value, merged_data


def main():
    """
    Main execution function demonstrating the evaluation pipeline.
    """
    import pickle
    from data_processing import prepare_train_test_split

    try:
        logger.info("Starting evaluation pipeline")

        # Load data
        df = pd.read_csv('pbp_cleaned_2224.csv')
        train_df, test_df, scaler, team_to_idx, teams = prepare_train_test_split(df)

        # Feature columns
        feature_cols = ['minutes_remaining', 'score_differential_post', 'adj_yardline',
                        'yards_gained', 'down', 'ydstogo', 'score_min']

        # Load enhanced model samples
        logger.info("Loading enhanced model samples")
        with open('enhanced_model_samples.pkl', 'rb') as f:
            samples = pickle.load(f)

        # Evaluate on test set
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

        # Plot ROC curve
        plot_roc_curve(y_test, y_pred, save_path='roc_curve.png')

        # Analyze parameters
        fixed_effects_df = analyze_fixed_effects(samples, feature_cols, save_path='fixed_effects.png')
        team_effects_df = analyze_team_effects(samples, teams, save_path='team_effects.png')
        home_adv_df = analyze_home_advantage(samples, teams, model_type='enhanced',
                                              save_path='home_advantage.png')

        # Scenario analysis
        scenario = [10.0, -6, 70, 0, 2, 10, -6/10.0]
        home_res, away_res, ha_effect = predict_scenario_win_probability(
            samples, teams, scenario, scaler,
            model_type='enhanced', save_prefix='scenario_analysis'
        )

        logger.info("\nTop 5 teams with highest win probability at home:")
        logger.info(f"\n{home_res[['team', 'win_prob']].head()}")

        logger.info("\nEvaluation pipeline completed successfully")

    except Exception as e:
        logger.error(f"Evaluation pipeline failed: {str(e)}")
        raise


if __name__ == "__main__":
    main()
