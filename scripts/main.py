"""
NFL Win Probability Bayesian Analysis - Main Pipeline

This script orchestrates the complete end-to-end pipeline:
1. Data downloading and preprocessing
2. Model training (both basic and enhanced models)
3. Model evaluation and analysis
4. Results visualization and reporting

Usage:
    python scripts/main.py [options]

Options:
    --years: Comma-separated list of years to download (default: 2022,2023,2024)
    --skip-download: Skip data download if data already exists
    --skip-basic: Skip training the basic model
    --skip-enhanced: Skip training the enhanced model
    --num-warmup: Number of MCMC warmup iterations (default: 1000)
    --num-samples: Number of MCMC samples (default: 1000)
    --num-chains: Number of MCMC chains (default: 1)
    --test-size: Test set proportion (default: 0.2)
    --platform: Computing platform 'gpu' or 'cpu' (default: gpu)
    --output-dir: Output directory (default: outputs)

Author: NFL Win Probability Project
"""

import os
import sys
import logging
import argparse
import json
import pickle
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

import pandas as pd
import numpy as np

# Import project modules
from data_processing import (
    download_nfl_data,
    preprocess_data,
    perform_eda,
    prepare_train_test_split
)
from model_building import (
    setup_jax_device,
    train_basic_model,
    train_enhanced_model
)
from evaluation import (
    evaluate_basic_model,
    evaluate_enhanced_model,
    plot_roc_curve,
    analyze_fixed_effects,
    analyze_team_effects,
    analyze_home_advantage,
    predict_scenario_win_probability
)


def setup_logging(output_dir: str) -> logging.Logger:
    """
    Configure logging to both file and console.

    Args:
        output_dir: Directory to save log file

    Returns:
        Configured logger instance
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Create log filename with timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(output_dir, f'pipeline_{timestamp}.log')

    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )

    logger = logging.getLogger(__name__)
    logger.info(f"Logging initialized. Log file: {log_file}")

    return logger


def parse_arguments() -> argparse.Namespace:
    """
    Parse command-line arguments.

    Returns:
        Parsed arguments namespace
    """
    parser = argparse.ArgumentParser(
        description='NFL Win Probability Bayesian Analysis Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument(
        '--years',
        type=str,
        default='2022,2023,2024',
        help='Comma-separated list of years to download (default: 2022,2023,2024)'
    )

    parser.add_argument(
        '--skip-download',
        action='store_true',
        help='Skip data download if data already exists'
    )

    parser.add_argument(
        '--skip-basic',
        action='store_true',
        help='Skip training the basic model'
    )

    parser.add_argument(
        '--skip-enhanced',
        action='store_true',
        help='Skip training the enhanced model'
    )

    parser.add_argument(
        '--num-warmup',
        type=int,
        default=1000,
        help='Number of MCMC warmup iterations (default: 1000)'
    )

    parser.add_argument(
        '--num-samples',
        type=int,
        default=1000,
        help='Number of MCMC samples (default: 1000)'
    )

    parser.add_argument(
        '--num-chains',
        type=int,
        default=1,
        help='Number of MCMC chains (default: 1)'
    )

    parser.add_argument(
        '--test-size',
        type=float,
        default=0.2,
        help='Test set proportion (default: 0.2)'
    )

    parser.add_argument(
        '--platform',
        type=str,
        default='gpu',
        choices=['gpu', 'cpu'],
        help='Computing platform (default: gpu)'
    )

    parser.add_argument(
        '--output-dir',
        type=str,
        default='outputs',
        help='Output directory (default: outputs)'
    )

    parser.add_argument(
        '--random-seed',
        type=int,
        default=14,
        help='Random seed for reproducibility (default: 14)'
    )

    return parser.parse_args()


def create_output_structure(base_dir: str) -> Dict[str, str]:
    """
    Create output directory structure.

    Args:
        base_dir: Base output directory

    Returns:
        Dictionary mapping output types to directories
    """
    structure = {
        'base': base_dir,
        'data': os.path.join(base_dir, 'data'),
        'models': os.path.join(base_dir, 'models'),
        'evaluation': os.path.join(base_dir, 'evaluation'),
        'visualizations': os.path.join(base_dir, 'visualizations'),
        'reports': os.path.join(base_dir, 'reports')
    }

    for dir_path in structure.values():
        os.makedirs(dir_path, exist_ok=True)

    return structure


def save_metadata(output_dirs: Dict[str, str], args: argparse.Namespace,
                  metadata: Dict[str, Any]) -> None:
    """
    Save pipeline metadata and configuration.

    Args:
        output_dirs: Dictionary of output directories
        args: Command-line arguments
        metadata: Additional metadata to save
    """
    config = {
        'timestamp': datetime.now().isoformat(),
        'configuration': vars(args),
        'metadata': metadata
    }

    config_file = os.path.join(output_dirs['reports'], 'pipeline_config.json')
    with open(config_file, 'w') as f:
        json.dump(config, f, indent=2, default=str)


def run_data_pipeline(args: argparse.Namespace, output_dirs: Dict[str, str],
                      logger: logging.Logger) -> tuple:
    """
    Execute data downloading and preprocessing pipeline.

    Args:
        args: Command-line arguments
        output_dirs: Dictionary of output directories
        logger: Logger instance

    Returns:
        Tuple of (train_df, test_df, scaler, team_to_idx, teams)
    """
    logger.info("=" * 80)
    logger.info("STEP 1: DATA DOWNLOADING AND PREPROCESSING")
    logger.info("=" * 80)

    # Parse years
    years = [int(y.strip()) for y in args.years.split(',')]
    logger.info(f"Years to process: {years}")

    # Check if cleaned data already exists
    cleaned_data_path = os.path.join(output_dirs['data'], 'pbp_cleaned.csv')

    if args.skip_download and os.path.exists(cleaned_data_path):
        logger.info(f"Loading existing cleaned data from {cleaned_data_path}")
        cleaned_data = pd.read_csv(cleaned_data_path)
    else:
        # Download raw data
        logger.info("Downloading NFL play-by-play data...")
        raw_data = download_nfl_data(years)

        # Save raw data
        raw_data_path = os.path.join(output_dirs['data'], 'pbp_raw.csv')
        raw_data.to_csv(raw_data_path, index=False)
        logger.info(f"Saved raw data to {raw_data_path}")

        # Preprocess data
        logger.info("Preprocessing data...")
        cleaned_data = preprocess_data(raw_data, output_path=cleaned_data_path)

    # Perform EDA
    logger.info("Performing exploratory data analysis...")
    eda_results = perform_eda(cleaned_data)

    # Save EDA results
    eda_summary_path = os.path.join(output_dirs['reports'], 'eda_summary.csv')
    eda_results['summary'].to_csv(eda_summary_path)
    logger.info(f"Saved EDA summary to {eda_summary_path}")

    # Prepare train/test split
    logger.info("Preparing train/test split...")
    train_df, test_df, scaler, team_to_idx, teams = prepare_train_test_split(
        cleaned_data,
        test_size=args.test_size,
        random_state=args.random_seed
    )

    # Save train/test data
    train_path = os.path.join(output_dirs['data'], 'train_data.csv')
    test_path = os.path.join(output_dirs['data'], 'test_data.csv')
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    logger.info(f"Saved train data to {train_path}")
    logger.info(f"Saved test data to {test_path}")

    # Save scaler and team mappings
    scaler_path = os.path.join(output_dirs['models'], 'scaler.pkl')
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)

    team_mapping_path = os.path.join(output_dirs['data'], 'team_mapping.json')
    with open(team_mapping_path, 'w') as f:
        json.dump({'team_to_idx': team_to_idx, 'teams': teams}, f, indent=2)

    logger.info(f"Saved scaler to {scaler_path}")
    logger.info(f"Saved team mappings to {team_mapping_path}")

    return train_df, test_df, scaler, team_to_idx, teams


def run_model_training(args: argparse.Namespace, output_dirs: Dict[str, str],
                       train_df: pd.DataFrame, logger: logging.Logger) -> Dict[str, Any]:
    """
    Execute model training pipeline.

    Args:
        args: Command-line arguments
        output_dirs: Dictionary of output directories
        train_df: Training DataFrame
        logger: Logger instance

    Returns:
        Dictionary containing trained models and samples
    """
    logger.info("\n" + "=" * 80)
    logger.info("STEP 2: MODEL TRAINING")
    logger.info("=" * 80)

    # Setup JAX device
    setup_jax_device(platform=args.platform)

    results = {}

    # Train basic model
    if not args.skip_basic:
        logger.info("\n" + "-" * 80)
        logger.info("Training Basic Model (Fixed Home Advantage)")
        logger.info("-" * 80)

        basic_samples_path = os.path.join(output_dirs['models'], 'basic_model_samples.pkl')
        mcmc_basic, samples_basic = train_basic_model(
            train_df,
            num_warmup=args.num_warmup,
            num_samples=args.num_samples,
            num_chains=args.num_chains,
            save_path=basic_samples_path
        )

        results['basic'] = {
            'mcmc': mcmc_basic,
            'samples': samples_basic,
            'path': basic_samples_path
        }
        logger.info(f"Basic model samples saved to {basic_samples_path}")

    # Train enhanced model
    if not args.skip_enhanced:
        logger.info("\n" + "-" * 80)
        logger.info("Training Enhanced Model (Team-Specific Home Advantage)")
        logger.info("-" * 80)

        enhanced_samples_path = os.path.join(output_dirs['models'], 'enhanced_model_samples.pkl')
        mcmc_enhanced, samples_enhanced = train_enhanced_model(
            train_df,
            num_warmup=args.num_warmup,
            num_samples=args.num_samples,
            num_chains=args.num_chains,
            save_path=enhanced_samples_path
        )

        results['enhanced'] = {
            'mcmc': mcmc_enhanced,
            'samples': samples_enhanced,
            'path': enhanced_samples_path
        }
        logger.info(f"Enhanced model samples saved to {enhanced_samples_path}")

    return results


def run_model_evaluation(args: argparse.Namespace, output_dirs: Dict[str, str],
                         models: Dict[str, Any], test_df: pd.DataFrame,
                         scaler: Any, teams: list, logger: logging.Logger) -> Dict[str, Any]:
    """
    Execute model evaluation and analysis pipeline.

    Args:
        args: Command-line arguments
        output_dirs: Dictionary of output directories
        models: Dictionary of trained models
        test_df: Test DataFrame
        scaler: Fitted scaler
        teams: List of team names
        logger: Logger instance

    Returns:
        Dictionary containing evaluation results
    """
    logger.info("\n" + "=" * 80)
    logger.info("STEP 3: MODEL EVALUATION AND ANALYSIS")
    logger.info("=" * 80)

    feature_cols = ['minutes_remaining', 'score_differential_post', 'adj_yardline',
                    'yards_gained', 'down', 'ydstogo', 'score_min']

    X_test = test_df[feature_cols].values
    y_test = test_df['win'].values

    evaluation_results = {}

    # Evaluate basic model
    if 'basic' in models:
        logger.info("\n" + "-" * 80)
        logger.info("Evaluating Basic Model")
        logger.info("-" * 80)

        samples_basic = models['basic']['samples']
        Z_test = test_df[['is_home']].values
        posteam_idx_test = test_df['posteam_idx'].values

        # Evaluation metrics
        metrics_path = os.path.join(output_dirs['evaluation'], 'basic_model_metrics.csv')
        y_pred_basic, metrics_basic = evaluate_basic_model(
            samples_basic, X_test, Z_test, posteam_idx_test, y_test,
            save_results_path=metrics_path
        )

        # ROC curve
        roc_path = os.path.join(output_dirs['visualizations'], 'basic_model_roc_curve.png')
        plot_roc_curve(y_test, y_pred_basic, save_path=roc_path)

        # Analyze parameters
        fixed_effects_path = os.path.join(output_dirs['visualizations'], 'basic_model_fixed_effects.png')
        fixed_effects_df = analyze_fixed_effects(samples_basic, feature_cols, save_path=fixed_effects_path)
        fixed_effects_df.to_csv(os.path.join(output_dirs['evaluation'], 'basic_model_fixed_effects.csv'), index=False)

        team_effects_path = os.path.join(output_dirs['visualizations'], 'basic_model_team_effects.png')
        team_effects_df = analyze_team_effects(samples_basic, teams, save_path=team_effects_path)
        team_effects_df.to_csv(os.path.join(output_dirs['evaluation'], 'basic_model_team_effects.csv'), index=False)

        home_adv_path = os.path.join(output_dirs['visualizations'], 'basic_model_home_advantage.png')
        home_adv_df = analyze_home_advantage(samples_basic, teams, model_type='basic', save_path=home_adv_path)
        home_adv_df.to_csv(os.path.join(output_dirs['evaluation'], 'basic_model_home_advantage.csv'), index=False)

        evaluation_results['basic'] = {
            'metrics': metrics_basic,
            'predictions': y_pred_basic,
            'fixed_effects': fixed_effects_df,
            'team_effects': team_effects_df,
            'home_advantage': home_adv_df
        }

    # Evaluate enhanced model
    if 'enhanced' in models:
        logger.info("\n" + "-" * 80)
        logger.info("Evaluating Enhanced Model")
        logger.info("-" * 80)

        samples_enhanced = models['enhanced']['samples']
        posteam_idx_test = test_df['posteam_idx'].values
        home_team_idx_test = test_df['home_team_idx'].values
        away_team_idx_test = test_df['away_team_idx'].values
        is_home_test = test_df['is_home'].values

        # Evaluation metrics
        metrics_path = os.path.join(output_dirs['evaluation'], 'enhanced_model_metrics.csv')
        y_pred_enhanced, metrics_enhanced = evaluate_enhanced_model(
            samples_enhanced, X_test, posteam_idx_test,
            home_team_idx_test, away_team_idx_test, is_home_test, y_test,
            save_results_path=metrics_path
        )

        # ROC curve
        roc_path = os.path.join(output_dirs['visualizations'], 'enhanced_model_roc_curve.png')
        plot_roc_curve(y_test, y_pred_enhanced, save_path=roc_path)

        # Analyze parameters
        fixed_effects_path = os.path.join(output_dirs['visualizations'], 'enhanced_model_fixed_effects.png')
        fixed_effects_df = analyze_fixed_effects(samples_enhanced, feature_cols, save_path=fixed_effects_path)
        fixed_effects_df.to_csv(os.path.join(output_dirs['evaluation'], 'enhanced_model_fixed_effects.csv'), index=False)

        team_effects_path = os.path.join(output_dirs['visualizations'], 'enhanced_model_team_effects.png')
        team_effects_df = analyze_team_effects(samples_enhanced, teams, save_path=team_effects_path)
        team_effects_df.to_csv(os.path.join(output_dirs['evaluation'], 'enhanced_model_team_effects.csv'), index=False)

        home_adv_path = os.path.join(output_dirs['visualizations'], 'enhanced_model_home_advantage.png')
        home_adv_df = analyze_home_advantage(samples_enhanced, teams, model_type='enhanced', save_path=home_adv_path)
        home_adv_df.to_csv(os.path.join(output_dirs['evaluation'], 'enhanced_model_home_advantage.csv'), index=False)

        # Scenario analysis
        logger.info("\n" + "-" * 80)
        logger.info("Running Scenario Analysis")
        logger.info("-" * 80)

        scenarios = [
            {
                'name': 'Close game, late in 4th quarter',
                'values': [10.0, -6, 70, 0, 2, 10, -0.6]
            },
            {
                'name': 'Trailing late, deep in own territory',
                'values': [4.0, -8, 90, 0, 4, 25, -2.0]
            },
            {
                'name': 'Leading early in game',
                'values': [40.0, 7, 50, 5, 1, 10, 0.175]
            }
        ]

        for i, scenario in enumerate(scenarios):
            logger.info(f"\nScenario {i+1}: {scenario['name']}")
            logger.info(f"Parameters: {scenario['values']}")

            prefix = os.path.join(output_dirs['visualizations'], f'scenario_{i+1}')
            home_res, away_res, ha_effect = predict_scenario_win_probability(
                samples_enhanced, teams, scenario['values'], scaler,
                model_type='enhanced', save_prefix=prefix
            )

            # Save scenario results
            home_res.to_csv(os.path.join(output_dirs['evaluation'], f'scenario_{i+1}_home.csv'), index=False)
            away_res.to_csv(os.path.join(output_dirs['evaluation'], f'scenario_{i+1}_away.csv'), index=False)
            ha_effect.to_csv(os.path.join(output_dirs['evaluation'], f'scenario_{i+1}_home_advantage.csv'), index=False)

            logger.info(f"Top 3 teams with highest win probability (home):")
            for idx, row in home_res.head(3).iterrows():
                logger.info(f"  {row['team']}: {row['win_prob']:.3f}")

        evaluation_results['enhanced'] = {
            'metrics': metrics_enhanced,
            'predictions': y_pred_enhanced,
            'fixed_effects': fixed_effects_df,
            'team_effects': team_effects_df,
            'home_advantage': home_adv_df
        }

    return evaluation_results


def generate_summary_report(output_dirs: Dict[str, str], evaluation_results: Dict[str, Any],
                            logger: logging.Logger) -> None:
    """
    Generate a summary report of the pipeline results.

    Args:
        output_dirs: Dictionary of output directories
        evaluation_results: Dictionary of evaluation results
        logger: Logger instance
    """
    logger.info("\n" + "=" * 80)
    logger.info("GENERATING SUMMARY REPORT")
    logger.info("=" * 80)

    report_path = os.path.join(output_dirs['reports'], 'summary_report.txt')

    with open(report_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("NFL WIN PROBABILITY BAYESIAN ANALYSIS - SUMMARY REPORT\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        # Model comparison
        if 'basic' in evaluation_results and 'enhanced' in evaluation_results:
            f.write("-" * 80 + "\n")
            f.write("MODEL COMPARISON\n")
            f.write("-" * 80 + "\n\n")

            metrics_basic = evaluation_results['basic']['metrics']
            metrics_enhanced = evaluation_results['enhanced']['metrics']

            f.write(f"{'Metric':<20} {'Basic Model':<15} {'Enhanced Model':<15} {'Difference':<15}\n")
            f.write("-" * 65 + "\n")

            for metric in ['accuracy', 'auc', 'brier', 'logloss']:
                basic_val = metrics_basic[metric]
                enhanced_val = metrics_enhanced[metric]
                diff = enhanced_val - basic_val
                f.write(f"{metric.capitalize():<20} {basic_val:<15.4f} {enhanced_val:<15.4f} {diff:+.4f}\n")

            f.write("\n")

        # Individual model results
        for model_name, results in evaluation_results.items():
            f.write("-" * 80 + "\n")
            f.write(f"{model_name.upper()} MODEL RESULTS\n")
            f.write("-" * 80 + "\n\n")

            metrics = results['metrics']
            f.write(f"Accuracy:      {metrics['accuracy']:.4f}\n")
            f.write(f"AUC:           {metrics['auc']:.4f}\n")
            f.write(f"Brier Score:   {metrics['brier']:.4f}\n")
            f.write(f"Log Loss:      {metrics['logloss']:.4f}\n\n")

            f.write("Confusion Matrix:\n")
            f.write(f"  True Negatives:  {metrics['true_negatives']}\n")
            f.write(f"  False Positives: {metrics['false_positives']}\n")
            f.write(f"  False Negatives: {metrics['false_negatives']}\n")
            f.write(f"  True Positives:  {metrics['true_positives']}\n\n")

            # Top 5 teams by strength
            if 'team_effects' in results:
                f.write("Top 5 Teams by Strength:\n")
                for idx, row in results['team_effects'].head(5).iterrows():
                    f.write(f"  {idx+1}. {row['team']}: {row['team_effect_mean']:.3f}\n")
                f.write("\n")

            # Home advantage
            if 'home_advantage' in results and model_name == 'enhanced':
                f.write("Top 5 Teams by Home Field Advantage:\n")
                top_ha = results['home_advantage'].nlargest(5, 'home_advantage_mean')
                for idx, row in top_ha.iterrows():
                    f.write(f"  {idx+1}. {row['team']}: {row['home_advantage_mean']:.3f}\n")
                f.write("\n")

        f.write("=" * 80 + "\n")
        f.write("END OF REPORT\n")
        f.write("=" * 80 + "\n")

    logger.info(f"Summary report saved to {report_path}")


def main():
    """
    Main execution function for the complete pipeline.
    """
    # Parse arguments
    args = parse_arguments()

    # Create output structure
    output_dirs = create_output_structure(args.output_dir)

    # Setup logging
    logger = setup_logging(output_dirs['base'])

    try:
        logger.info("=" * 80)
        logger.info("NFL WIN PROBABILITY BAYESIAN ANALYSIS PIPELINE")
        logger.info("=" * 80)
        logger.info(f"Output directory: {args.output_dir}")
        logger.info(f"Configuration: {vars(args)}")

        # Step 1: Data Pipeline
        train_df, test_df, scaler, team_to_idx, teams = run_data_pipeline(
            args, output_dirs, logger
        )

        # Save metadata
        metadata = {
            'n_train': len(train_df),
            'n_test': len(test_df),
            'n_teams': len(teams),
            'teams': teams,
            'feature_columns': ['minutes_remaining', 'score_differential_post',
                               'adj_yardline', 'yards_gained', 'down',
                               'ydstogo', 'score_min']
        }
        save_metadata(output_dirs, args, metadata)

        # Step 2: Model Training
        models = run_model_training(args, output_dirs, train_df, logger)

        # Step 3: Model Evaluation
        evaluation_results = run_model_evaluation(
            args, output_dirs, models, test_df, scaler, teams, logger
        )

        # Step 4: Generate Summary Report
        generate_summary_report(output_dirs, evaluation_results, logger)

        # Final summary
        logger.info("\n" + "=" * 80)
        logger.info("PIPELINE COMPLETED SUCCESSFULLY")
        logger.info("=" * 80)
        logger.info(f"\nAll outputs saved to: {args.output_dir}/")
        logger.info("\nOutput structure:")
        logger.info(f"  - Data:           {output_dirs['data']}/")
        logger.info(f"  - Models:         {output_dirs['models']}/")
        logger.info(f"  - Evaluation:     {output_dirs['evaluation']}/")
        logger.info(f"  - Visualizations: {output_dirs['visualizations']}/")
        logger.info(f"  - Reports:        {output_dirs['reports']}/")

        return 0

    except Exception as e:
        logger.error(f"\n{'=' * 80}")
        logger.error("PIPELINE FAILED")
        logger.error(f"{'=' * 80}")
        logger.error(f"Error: {str(e)}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
