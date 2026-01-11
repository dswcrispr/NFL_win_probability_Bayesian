"""
NFL Win Probability Bayesian Model Building Module

This module implements hierarchical Bayesian logistic regression models
for predicting NFL in-game win probabilities using NumPyro.

Two models are implemented:
1. Basic Model: Fixed home field advantage effect
2. Enhanced Model: Team-specific varying home field advantage

Author: NFL Win Probability Project
"""

import logging
from typing import Dict, Tuple, Optional
import pickle
import pandas as pd
import numpy as np
import jax
import jax.numpy as jnp
from jax import random
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def setup_jax_device(platform: str = "gpu", num_devices: int = 1) -> None:
    """
    Configure JAX device settings for computation.

    Args:
        platform: Computing platform ('gpu' or 'cpu')
        num_devices: Number of devices to use

    Raises:
        RuntimeError: If GPU is requested but not available
    """
    try:
        devices = jax.devices(platform)
        logger.info(f"JAX devices available: {devices}")
        numpyro.set_platform(platform)
        numpyro.set_host_device_count(num_devices)
        logger.info(f"Set JAX platform to {platform} with {num_devices} device(s)")
    except RuntimeError as e:
        logger.warning(f"Failed to set {platform} platform: {e}")
        logger.info("Falling back to CPU")
        numpyro.set_platform("cpu")


def hierarchical_logistic_regression(
    X: jnp.ndarray,
    Z: jnp.ndarray,
    posteam_idx: jnp.ndarray,
    y: Optional[jnp.ndarray] = None,
    num_teams: int = 32
) -> jnp.ndarray:
    """
    Basic hierarchical Bayesian logistic regression model with fixed home advantage.

    Model Structure:
    - Fixed effects (beta) for game situation variables
    - Fixed home field advantage effect (gamma)
    - Hierarchical team-specific random effects

    Args:
        X: Feature matrix (n_plays, n_features) - game situation variables
        Z: Home team indicator matrix (n_plays, 1)
        posteam_idx: Team indices for each play (n_plays,)
        y: Binary outcome (1 = posteam wins, 0 = posteam loses)
        num_teams: Number of unique teams

    Returns:
        Logits for win probability prediction
    """
    # Fixed effects priors for game situation variables
    beta = numpyro.sample('beta', dist.Normal(0., 2.), sample_shape=(X.shape[1],))

    # Fixed effects prior for home advantage
    gamma = numpyro.sample('gamma', dist.Normal(0., 2.), sample_shape=(Z.shape[1],))

    # Hierarchical priors for team effects
    mu_team = numpyro.sample('mu_team', dist.Normal(0., 1.))
    sigma_team = numpyro.sample('sigma_team', dist.HalfNormal(1.))

    # Team-specific random effects (non-centered parameterization)
    with numpyro.plate('teams', num_teams):
        team_effect_raw = numpyro.sample('team_effect_raw', dist.Normal(0., 1.))

    # Transform to actual team effects
    team_effect = mu_team + sigma_team * team_effect_raw

    # Linear predictor
    fixed_effects = jnp.dot(X, beta)              # Game situation effects
    home_advantage = jnp.dot(Z, gamma)            # Home field advantage effect
    team_contributions = team_effect[posteam_idx] # Team-specific random effects

    logits = fixed_effects + home_advantage + team_contributions

    # Likelihood
    numpyro.sample('y', dist.Bernoulli(logits=logits), obs=y)

    # Store transformed parameters for easier access
    numpyro.deterministic('team_effect', team_effect)

    return logits


def team_specific_home_advantage_model(
    X: jnp.ndarray,
    posteam_idx: jnp.ndarray,
    home_team_idx: jnp.ndarray,
    away_team_idx: jnp.ndarray,
    is_home: jnp.ndarray,
    y: Optional[jnp.ndarray] = None,
    num_teams: int = 32
) -> jnp.ndarray:
    """
    Enhanced hierarchical Bayesian model with team-specific home field advantages.

    Model Structure:
    - Fixed effects (beta) for game situation variables
    - Hierarchical team strength parameters
    - Hierarchical team-specific home field advantage parameters
    - Opponent team effect included

    Args:
        X: Feature matrix (n_plays, n_features) - game situation variables
        posteam_idx: Possession team indices (n_plays,)
        home_team_idx: Home team indices (n_plays,)
        away_team_idx: Away team indices (n_plays,)
        is_home: Binary indicator if posteam is home team (n_plays,)
        y: Binary outcome (1 = posteam wins, 0 = posteam loses)
        num_teams: Number of unique teams

    Returns:
        Logits for win probability prediction
    """
    # Fixed effects priors for game situation variables
    beta = numpyro.sample('beta', dist.Normal(0., 2.), sample_shape=(X.shape[1],))

    # Team strength parameters (overall team quality)
    mu_team = numpyro.sample('mu_team', dist.Normal(0., 1.))
    sigma_team = numpyro.sample('sigma_team', dist.HalfNormal(1.))

    with numpyro.plate('teams', num_teams):
        team_effect_raw = numpyro.sample('team_effect_raw', dist.Normal(0., 1.))

    # Team-specific home advantage parameters
    mu_home_adv = numpyro.sample('mu_home_adv', dist.Normal(0., 1.))
    sigma_home_adv = numpyro.sample('sigma_home_adv', dist.HalfNormal(1.))

    with numpyro.plate('home_advantages', num_teams):
        home_advantage_raw = numpyro.sample('home_advantage_raw', dist.Normal(0., 1.))

    # Transform to actual team effects and home advantages
    team_effect = mu_team + sigma_team * team_effect_raw
    home_advantage = mu_home_adv + sigma_home_adv * home_advantage_raw

    # Linear predictor components
    game_situation = jnp.dot(X, beta)  # Game situation effects

    # Team advantage calculation
    team_contribution = team_effect[posteam_idx]

    # Apply home advantage when possession team is home team
    home_advantage_effect = is_home * home_advantage[posteam_idx]

    # Calculate opponent's team effect (negative contribution)
    opponent_idx = jnp.where(is_home, away_team_idx, home_team_idx)
    opponent_effect = -team_effect[opponent_idx]

    # Final logits
    logits = game_situation + team_contribution + home_advantage_effect + opponent_effect

    # Likelihood
    numpyro.sample('y', dist.Bernoulli(logits=logits), obs=y)

    # Store transformed parameters for easier access
    numpyro.deterministic('team_effect', team_effect)
    numpyro.deterministic('home_advantage', home_advantage)

    return logits


def run_inference(
    model: callable,
    data: Dict[str, jnp.ndarray],
    num_warmup: int = 1000,
    num_samples: int = 1000,
    num_chains: int = 1,
    rng_seed: int = 0
) -> Tuple[MCMC, Dict[str, jnp.ndarray]]:
    """
    Run MCMC inference using NUTS sampler.

    Args:
        model: NumPyro model function
        data: Dictionary containing model inputs (X, y, team indices, etc.)
        num_warmup: Number of warmup/burn-in iterations
        num_samples: Number of posterior samples to collect
        num_chains: Number of MCMC chains to run
        rng_seed: Random seed for reproducibility

    Returns:
        Tuple containing:
            - mcmc: MCMC object with sampling results
            - posterior_samples: Dictionary of posterior samples
    """
    logger.info(f"Starting MCMC inference with {num_chains} chain(s)")
    logger.info(f"Warmup: {num_warmup}, Samples: {num_samples}")

    # NUTS sampler setup
    kernel = NUTS(model)

    # MCMC setup
    mcmc = MCMC(
        kernel,
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=num_chains,
        progress_bar=True
    )

    # Run sampling
    rng_key = random.PRNGKey(rng_seed)
    mcmc.run(rng_key, **data)

    # Convergence diagnostics
    logger.info("MCMC sampling completed. Convergence diagnostics:")
    mcmc.print_summary()

    # Get posterior samples
    posterior_samples = mcmc.get_samples()
    logger.info(f"Collected {num_samples} posterior samples")

    return mcmc, posterior_samples


def train_basic_model(
    train_df: pd.DataFrame,
    num_warmup: int = 1000,
    num_samples: int = 1000,
    num_chains: int = 1,
    save_path: Optional[str] = None
) -> Tuple[MCMC, Dict[str, jnp.ndarray]]:
    """
    Train the basic hierarchical logistic regression model.

    Args:
        train_df: Training DataFrame with preprocessed features
        num_warmup: Number of warmup iterations
        num_samples: Number of posterior samples
        num_chains: Number of MCMC chains
        save_path: Optional path to save model samples (e.g., 'basic_model_samples.pkl')

    Returns:
        Tuple of (mcmc object, posterior samples dictionary)
    """
    logger.info("Training basic model (fixed home advantage)")

    # Extract features and target
    feature_cols = ['minutes_remaining', 'score_differential_post', 'adj_yardline',
                    'yards_gained', 'down', 'ydstogo', 'score_min']

    X_train = train_df[feature_cols].values
    Z_train = train_df[['is_home']].values
    y_train = train_df['win'].values
    posteam_idx_train = train_df['posteam_idx'].values
    num_teams = train_df['posteam_idx'].nunique()

    logger.info(f"X_train shape: {X_train.shape}")
    logger.info(f"Z_train shape: {Z_train.shape}")
    logger.info(f"y_train shape: {y_train.shape}")
    logger.info(f"Number of teams: {num_teams}")

    # Prepare data for NumPyro
    train_data = {
        'X': jnp.array(X_train),
        'Z': jnp.array(Z_train),
        'y': jnp.array(y_train),
        'posteam_idx': jnp.array(posteam_idx_train),
        'num_teams': num_teams
    }

    # Run inference
    mcmc, samples = run_inference(
        hierarchical_logistic_regression,
        train_data,
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=num_chains
    )

    # Save if path provided
    if save_path:
        with open(save_path, 'wb') as f:
            pickle.dump(samples, f)
        logger.info(f"Saved model samples to {save_path}")

    return mcmc, samples


def train_enhanced_model(
    train_df: pd.DataFrame,
    num_warmup: int = 1000,
    num_samples: int = 1000,
    num_chains: int = 1,
    save_path: Optional[str] = None
) -> Tuple[MCMC, Dict[str, jnp.ndarray]]:
    """
    Train the enhanced model with team-specific home field advantages.

    Args:
        train_df: Training DataFrame with preprocessed features
        num_warmup: Number of warmup iterations
        num_samples: Number of posterior samples
        num_chains: Number of MCMC chains
        save_path: Optional path to save model samples (e.g., 'enhanced_model_samples.pkl')

    Returns:
        Tuple of (mcmc object, posterior samples dictionary)
    """
    logger.info("Training enhanced model (team-specific home advantage)")

    # Extract features and target
    feature_cols = ['minutes_remaining', 'score_differential_post', 'adj_yardline',
                    'yards_gained', 'down', 'ydstogo', 'score_min']

    X_train = train_df[feature_cols].values
    y_train = train_df['win'].values
    posteam_idx_train = train_df['posteam_idx'].values
    home_team_idx_train = train_df['home_team_idx'].values
    away_team_idx_train = train_df['away_team_idx'].values
    is_home_train = train_df['is_home'].values
    num_teams = train_df['posteam_idx'].nunique()

    logger.info(f"X_train shape: {X_train.shape}")
    logger.info(f"y_train shape: {y_train.shape}")
    logger.info(f"Number of teams: {num_teams}")

    # Prepare data for NumPyro
    train_data = {
        'X': jnp.array(X_train),
        'y': jnp.array(y_train),
        'posteam_idx': jnp.array(posteam_idx_train),
        'home_team_idx': jnp.array(home_team_idx_train),
        'away_team_idx': jnp.array(away_team_idx_train),
        'is_home': jnp.array(is_home_train),
        'num_teams': num_teams
    }

    # Run inference
    mcmc, samples = run_inference(
        team_specific_home_advantage_model,
        train_data,
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=num_chains
    )

    # Save if path provided
    if save_path:
        with open(save_path, 'wb') as f:
            pickle.dump(samples, f)
        logger.info(f"Saved model samples to {save_path}")

    return mcmc, samples


def load_model_samples(file_path: str) -> Dict[str, jnp.ndarray]:
    """
    Load saved posterior samples from file.

    Args:
        file_path: Path to pickled samples file

    Returns:
        Dictionary of posterior samples

    Raises:
        FileNotFoundError: If file doesn't exist
    """
    logger.info(f"Loading model samples from {file_path}")
    try:
        with open(file_path, 'rb') as f:
            samples = pickle.load(f)
        logger.info("Model samples loaded successfully")
        return samples
    except FileNotFoundError:
        logger.error(f"Model file not found: {file_path}")
        raise


def main():
    """
    Main execution function demonstrating model training pipeline.
    """
    from data_processing import prepare_train_test_split
    import pandas as pd

    try:
        # Setup JAX
        setup_jax_device(platform="gpu")

        # Load cleaned data
        logger.info("Loading cleaned data")
        df = pd.read_csv('pbp_cleaned_2224.csv')

        # Prepare train/test split
        train_df, test_df, scaler, team_to_idx, teams = prepare_train_test_split(df)

        # Train basic model
        logger.info("\n" + "="*50)
        logger.info("TRAINING BASIC MODEL")
        logger.info("="*50)
        mcmc_basic, samples_basic = train_basic_model(
            train_df,
            num_warmup=1000,
            num_samples=1000,
            save_path='basic_model_samples.pkl'
        )

        # Train enhanced model
        logger.info("\n" + "="*50)
        logger.info("TRAINING ENHANCED MODEL")
        logger.info("="*50)
        mcmc_enhanced, samples_enhanced = train_enhanced_model(
            train_df,
            num_warmup=1000,
            num_samples=1000,
            save_path='enhanced_model_samples.pkl'
        )

        logger.info("\nModel training pipeline completed successfully")

        return {
            'basic_model': {'mcmc': mcmc_basic, 'samples': samples_basic},
            'enhanced_model': {'mcmc': mcmc_enhanced, 'samples': samples_enhanced}
        }

    except Exception as e:
        logger.error(f"Model training pipeline failed: {str(e)}")
        raise


if __name__ == "__main__":
    main()
