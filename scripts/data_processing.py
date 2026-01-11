"""
NFL Win Probability Data Processing Module

This module handles downloading, preprocessing, and exploratory data analysis
of NFL play-by-play data for Bayesian win probability modeling.

Author: NFL Win Probability Project
"""

import logging
from typing import List, Tuple, Dict
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def download_nfl_data(years: List[int]) -> pd.DataFrame:
    """
    Download NFL play-by-play data from nflverse repository for specified years.

    Args:
        years: List of NFL seasons to download (e.g., [2022, 2023, 2024])

    Returns:
        Concatenated DataFrame containing all play-by-play data

    Raises:
        ValueError: If years list is empty or contains invalid years
        ConnectionError: If download fails
    """
    if not years:
        raise ValueError("Years list cannot be empty")

    if any(year < 2000 or year > 2030 for year in years):
        raise ValueError("Invalid year range. Expected years between 2000-2030")

    logger.info(f"Downloading NFL play-by-play data for years: {years}")

    pbp_data = {}
    for year in years:
        try:
            url = f'https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{year}.csv.gz'
            logger.info(f"Downloading data for {year} season from {url}")
            pbp_data[year] = pd.read_csv(url, compression='gzip', low_memory=False)
            logger.info(f"Successfully downloaded {len(pbp_data[year])} plays for {year} season")
        except Exception as e:
            logger.error(f"Failed to download data for year {year}: {str(e)}")
            raise ConnectionError(f"Failed to download data for year {year}") from e

    # Concatenate all years
    pbp_all_years = pd.concat(pbp_data.values(), ignore_index=True)
    logger.info(f"Total plays downloaded: {len(pbp_all_years)}")

    return pbp_all_years


def preprocess_data(df: pd.DataFrame, output_path: str = None) -> pd.DataFrame:
    """
    Preprocess NFL play-by-play data for win probability modeling.

    This function:
    - Selects relevant columns
    - Filters regular season games
    - Removes plays with missing essential data
    - Creates derived features (home indicator, win indicator, etc.)
    - Transforms time to minutes and creates score differentials

    Args:
        df: Raw play-by-play DataFrame
        output_path: Optional path to save cleaned data (e.g., 'pbp_cleaned_2224.csv')

    Returns:
        Cleaned and preprocessed DataFrame

    Raises:
        ValueError: If required columns are missing
    """
    logger.info("Starting data preprocessing")
    logger.info(f"Input data shape: {df.shape}")

    # Define columns to keep
    required_columns = [
        "play_id", "game_id", 'old_game_id', 'season_type', 'season',
        "home_team", "home_score", "away_team", "away_score",
        'total_home_score', 'total_away_score', 'score_differential_post',
        'down', 'desc', "game_seconds_remaining", "yardline_100",
        'yards_gained', "result", "posteam", "defteam",
        "play_type", "series_result", 'ydstogo'
    ]

    # Check for missing columns
    missing_cols = set(required_columns) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    # Select the columns
    df_pre = df[required_columns].copy()

    # Define score_differential
    df_pre['score_differential'] = df_pre['total_home_score'] - df_pre['total_away_score']

    # Filter only regular season games
    initial_count = len(df_pre)
    df_pre = df_pre[df_pre['season_type'] == 'REG']
    logger.info(f"Filtered to regular season: {len(df_pre)} plays (removed {initial_count - len(df_pre)})")

    # Filter by play type and score changes
    df_pre = (
        df_pre.sort_values(["game_id", "play_id"])
        .groupby("game_id", group_keys=False)
        .apply(lambda group: group[
            (group["play_type"].isin(["pass", "run", "field_goal", "punt", "kickoff", 'extra_point'])) |
            (group["score_differential"] != group["score_differential"].shift(fill_value=0))
        ], include_groups=False)
        .reset_index(drop=True)
    )
    logger.info(f"After play type filtering: {len(df_pre)} plays")

    # Fill missing down data for extra_point kicks
    df_pre.loc[df_pre['play_type'] == 'extra_point', 'down'] = 4
    df_pre.loc[df_pre['play_type'] == 'extra_point', 'ydstogo'] = 0

    # Remove plays with missing essential data
    essential_cols = ["score_differential", "game_seconds_remaining", "yardline_100",
                      'play_type', 'down', 'ydstogo']
    before_dropna = len(df_pre)
    df_cleaned = df_pre.dropna(subset=essential_cols).copy()
    logger.info(f"Removed {before_dropna - len(df_cleaned)} plays with missing essential data")

    # Define home and win variables
    df_cleaned['home'] = (df_cleaned['posteam'] == df_cleaned['home_team']).astype(int)
    df_cleaned['homewin'] = (df_cleaned['result'] > 0).astype(int)
    df_cleaned['win'] = (
        (df_cleaned['homewin'] * df_cleaned['home']) +
        ((1 - df_cleaned['homewin']) * (1 - df_cleaned['home']))
    )

    # Transform remaining time to minutes
    df_cleaned["minutes_remaining"] = df_cleaned["game_seconds_remaining"] / 60
    df_cleaned = df_cleaned.drop(['game_seconds_remaining', 'result'], axis=1)

    # Create adjusted yardline column
    df_cleaned.insert(
        loc=df_cleaned.columns.get_loc('yards_gained') + 1,
        column='adj_yardline',
        value=df_cleaned['yardline_100'] - df_cleaned['yards_gained']
    )

    # Remove kickoff and no_play data
    before_filter = len(df_cleaned)
    df_cleaned = df_cleaned[~df_cleaned['play_type'].isin(['kickoff', 'no_play'])]
    logger.info(f"Removed {before_filter - len(df_cleaned)} kickoff/no_play entries")

    # Create score per minute feature (clipped for outliers)
    df_cleaned['score_min'] = df_cleaned['score_differential_post'] / df_cleaned['minutes_remaining']
    df_cleaned['score_min'] = df_cleaned['score_min'].clip(-1500, 150)

    # Final cleanup
    before_final = len(df_cleaned)
    df_cleaned = df_cleaned.dropna()
    logger.info(f"Final cleanup removed {before_final - len(df_cleaned)} plays")
    logger.info(f"Final cleaned data shape: {df_cleaned.shape}")

    # Save if path provided
    if output_path:
        df_cleaned.to_csv(output_path, index=False)
        logger.info(f"Saved cleaned data to {output_path}")

    return df_cleaned


def perform_eda(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Perform exploratory data analysis on cleaned NFL data.

    Note: This function returns summary statistics only.
    For visualizations, use the visualization functions separately.

    Args:
        df: Cleaned play-by-play DataFrame

    Returns:
        Dictionary containing:
            - 'summary': Basic summary statistics
            - 'missing': Missing value counts
            - 'win_stats': Win probability by various features
    """
    logger.info("Performing exploratory data analysis")

    results = {}

    # Summary statistics
    results['summary'] = df.describe()
    logger.info("Generated summary statistics")

    # Missing values
    results['missing'] = df.isnull().sum()
    total_missing = df.isnull().sum().sum()
    logger.info(f"Total missing values: {total_missing}")

    # Win statistics by key features
    win_stats = {}
    for col in ['score_differential_post', 'adj_yardline', 'yards_gained', 'down', 'ydstogo']:
        if col in df.columns:
            win_stats[col] = df.groupby('win')[col].describe()

    results['win_stats'] = win_stats
    logger.info("Generated win statistics")

    return results


def prepare_train_test_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 14
) -> Tuple[pd.DataFrame, pd.DataFrame, StandardScaler, Dict[str, int], List[str]]:
    """
    Split data into train/test sets and prepare features for modeling.

    The split is done by game_id to maintain game structure integrity.

    Args:
        df: Cleaned play-by-play DataFrame
        test_size: Proportion of games to use for testing
        random_state: Random seed for reproducibility

    Returns:
        Tuple containing:
            - train_df: Training DataFrame with normalized features
            - test_df: Test DataFrame with normalized features
            - scaler: Fitted StandardScaler object
            - team_to_idx: Dictionary mapping team names to indices
            - teams: List of unique team names
    """
    from sklearn.model_selection import train_test_split

    logger.info("Preparing train/test split")

    # Sort to maintain temporal order
    df_sorted = df.sort_values(by=['old_game_id', 'play_id'])

    # Split data by game ID to maintain structure
    unique_games = df_sorted["old_game_id"].unique()
    train_games, test_games = train_test_split(
        unique_games,
        test_size=test_size,
        random_state=random_state
    )

    # Create train and test dataframes
    train_df = df_sorted[df_sorted["old_game_id"].isin(train_games)].copy()
    test_df = df_sorted[df_sorted["old_game_id"].isin(test_games)].copy()

    logger.info(f"Train set: {len(train_df)} plays from {len(train_games)} games")
    logger.info(f"Test set: {len(test_df)} plays from {len(test_games)} games")

    # Create team indices
    teams = train_df['posteam'].unique()
    team_to_idx = {team: i for i, team in enumerate(teams)}

    # Add team indices to both datasets
    train_df['posteam_idx'] = train_df['posteam'].map(team_to_idx)
    train_df['home_team_idx'] = train_df['home_team'].map(team_to_idx)
    train_df['away_team_idx'] = train_df['away_team'].map(team_to_idx)
    train_df['is_home'] = (train_df['posteam'] == train_df['home_team']).astype(int)

    test_df['posteam_idx'] = test_df['posteam'].map(team_to_idx)
    test_df['home_team_idx'] = test_df['home_team'].map(team_to_idx)
    test_df['away_team_idx'] = test_df['away_team'].map(team_to_idx)
    test_df['is_home'] = (test_df['posteam'] == test_df['home_team']).astype(int)

    # Normalize continuous variables using only training data
    scaler = StandardScaler()
    cols_to_scale = [
        'minutes_remaining', 'score_differential_post', 'adj_yardline',
        'yards_gained', 'down', 'ydstogo', 'score_min'
    ]

    train_df[cols_to_scale] = scaler.fit_transform(train_df[cols_to_scale])
    test_df[cols_to_scale] = scaler.transform(test_df[cols_to_scale])

    logger.info("Features normalized using StandardScaler")
    logger.info(f"Number of teams: {len(teams)}")

    return train_df, test_df, scaler, team_to_idx, list(teams)


def main():
    """
    Main execution function demonstrating the complete data processing pipeline.
    """
    try:
        # Download data for 2022-2024 seasons
        years = [2022, 2023, 2024]
        raw_data = download_nfl_data(years)

        # Preprocess data
        cleaned_data = preprocess_data(raw_data, output_path='pbp_cleaned_2224.csv')

        # Perform EDA
        eda_results = perform_eda(cleaned_data)
        logger.info("EDA Summary:")
        logger.info(f"\n{eda_results['summary']}")

        # Prepare train/test split
        train_df, test_df, scaler, team_to_idx, teams = prepare_train_test_split(cleaned_data)

        logger.info("Data processing pipeline completed successfully")
        logger.info(f"Teams in dataset: {teams}")

        return {
            'train_df': train_df,
            'test_df': test_df,
            'scaler': scaler,
            'team_to_idx': team_to_idx,
            'teams': teams
        }

    except Exception as e:
        logger.error(f"Data processing pipeline failed: {str(e)}")
        raise


if __name__ == "__main__":
    main()
