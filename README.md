# Hierarchical Bayesian Modeling of In-Play NFL Win Probability

A sophisticated probabilistic framework for real-time NFL win probability prediction using Bayesian Hierarchical Models (BHMs) with modern inference techniques. This project demonstrates advanced statistical modeling, high-performance computing with JAX/NumPyro, and production-ready software engineering practices.

**Authors:** Yeonsoo Lim, Seunghoon Han, Geonwoo Shin, 
**Institution:** Johns Hopkins University
**Course:** Probabilistic Machine Learning (553.724) by Pf Holden Lee
---

## 📊 Project Overview

Predicting win probability in real-time during NFL games is challenging due to dynamic game states and varying team strengths. This project develops and compares two Bayesian Hierarchical Models to estimate in-play win probability, offering:

- **Uncertainty Quantification**: Full posterior distributions for all predictions
- **Team-Specific Effects**: Hierarchical structure captures latent team strengths and home advantages
- **Interpretability**: Clear separation of game situation effects, team quality, and home field advantage
- **Scalability**: GPU-accelerated inference using Hamiltonian Monte Carlo (NUTS)

### Key Results
- **AUC**: 0.816 (Base Model) | 0.818 (Enhanced Model)
- **Accuracy**: ~73% on held-out test set
- **Brier Score**: 0.176 (well-calibrated probabilistic predictions)
- **Kendall's τ = 0.217** between home advantage and fan attendance (p = 0.089)

---

## 🎯 Problem Statement

Traditional win probability models often:
- Lack uncertainty quantification
- Treat all teams identically
- Assume uniform home field advantage
- Use point estimates without confidence intervals

Our Bayesian approach addresses these limitations by:
1. **Modeling hierarchical structure**: Teams share information through partial pooling
2. **Quantifying uncertainty**: Posterior distributions for all parameters and predictions
3. **Capturing heterogeneity**: Team-specific strengths and home advantages
4. **Enabling interpretability**: Clear decomposition of effects

---

## 📁 Data Overview

### Data Source
Play-by-play data from [nflverse-data repository](https://github.com/nflverse/nflverse-data) (open-source NFL data)

### Coverage
- **Seasons**: 2022, 2023, 2024 regular seasons
- **Games**: 815 games (652 training, 163 testing)
- **Plays**: 114,165 total observations (91,304 training, 22,861 testing)
- **Teams**: All 32 NFL teams
- **Split Strategy**: 80/20 train-test split by game ID to prevent data leakage

### Key Features

| Feature | Description | Importance |
|---------|-------------|------------|
| `score_differential_post` | Score difference after the play | **Highest** (β ≈ 1.49) |
| `minutes_remaining` | Time left in game | High (β ≈ -0.07) |
| `adj_yardline` | Distance to opponent's endzone | Moderate (β ≈ -0.14) |
| `down` | Current down (1st-4th) | Moderate (β ≈ -0.13) |
| `ydstogo` | Yards needed for first down | Low (β ≈ -0.03) |
| `yards_gained` | Yards gained on current play | Low (β ≈ 0.06) |
| `score_min` | Score differential per minute remaining | High (β ≈ 2.38-3.04) |

**Engineered Features:**
- Binary outcome `win` (1 = possession team wins)
- `is_home` indicator
- `score_min` = score_differential / minutes_remaining (captures urgency)
- Standardized continuous predictors (fitted on training data only)

---

## 🔬 Methodology

### Model Architecture

We implement two hierarchical Bayesian logistic regression models:

#### **Model 1: Base Model (Fixed Home Advantage)**

```
logit(p_win) = X'β + γ·I(home) + α_j
```

Where:
- **X'β**: Game situation fixed effects (7 parameters)
- **γ**: Fixed home field advantage (shared across all teams)
- **α_j**: Team-specific random effects (32 teams)
  - α_j ~ N(μ_team, σ²_team)

**Total Parameters**: 42 (7 fixed effects + 1 home advantage + 32 team effects + 2 hyperparameters)

#### **Model 2: Enhanced Model (Team-Specific Home Advantage)**

```
logit(p_win) = X'β + δ_j·I(home) + α_j - α_k
```

Where:
- **X'β**: Game situation fixed effects (7 parameters)
- **δ_j**: Team-specific home advantage random effects (32 teams)
  - δ_j ~ N(μ_home, σ²_home)
- **α_j**: Possession team strength
- **α_k**: Opponent team strength (explicitly modeled)

**Total Parameters**: 74+ (7 fixed effects + 32 team effects + 32 home advantages + 4 hyperparameters)

### Why Hierarchical Bayesian Modeling?

1. **Partial Pooling**: Shares information across teams while preserving individual differences
   - Shrinks extreme estimates toward the group mean
   - More stable predictions for teams with limited data

2. **Uncertainty Quantification**: Full posterior distributions
   - Credible intervals for all parameters
   - Probabilistic predictions with confidence bounds

3. **Flexibility**: Accommodates complex hierarchical structures
   - Team-level effects nested within league-wide trends
   - Natural framework for random effects

4. **Interpretability**: Explicit separation of effects
   - Game situation (β)
   - Team strength (α)
   - Home advantage (γ or δ)

### Inference Method: Hamiltonian Monte Carlo (NUTS)

**Why NUTS over Traditional MCMC?**

With 70+ parameters, traditional methods (Gibbs sampling, Metropolis-Hastings) suffer from:
- Poor mixing in high dimensions
- Slow convergence
- High autocorrelation

**NUTS Advantages:**
- **Gradient-based exploration**: Uses ∇log π(θ) to guide sampling
- **Adaptive trajectory length**: Automatically stops before doubling back
- **Efficient in high dimensions**: Exploits geometric structure
- **Fast convergence**: Achieves R̂ ≈ 1.00 with ESS > 80 for all parameters

**Implementation Details:**
- **Framework**: NumPyro with JAX backend
- **Hardware**: NVIDIA A100 GPU (Google Colab)
- **Sampling**: 1,000 warmup + 1,000 sampling iterations
- **Acceptance Rate**: 0.92-0.94 (optimal range: 0.8-0.95)
- **Divergences**: 0 (indicating well-behaved sampling)
- **Non-centered Parameterization**: Used to avoid funnel geometry
  - α_j = μ_team + σ_team · α_j^raw where α_j^raw ~ N(0,1)

**Computational Efficiency:**
- CPU: 2-4 hours for full pipeline
- GPU: 30-60 minutes for full pipeline
- ~37 iterations/second with GPU acceleration

---

## 🏆 Key Results & Findings

### Model Performance Metrics

| Metric | Base Model | Enhanced Model | Interpretation |
|--------|------------|----------------|----------------|
| **Accuracy** | 0.7332 | 0.7313 | Correct predictions ~73% of time |
| **AUC** | 0.8157 | **0.8177** | Excellent ranking of predictions |
| **Brier Score** | 0.1757 | 0.1761 | Well-calibrated probabilities |
| **Log Loss** | 0.5212 | 0.5221 | Similar probabilistic accuracy |
| **Confusion Matrix** | TN=8344, FP=2842<br>FN=3258, TP=8417 | TN=7853, FP=3333<br>FN=2810, TP=8865 | Enhanced model: more sensitive |

**Key Takeaway**: Both models perform similarly, but the Enhanced Model provides richer interpretability by capturing team-specific home advantages.

### Parameter Insights

#### Fixed Effects (Game Situation)

| Predictor | Effect Size (β) | Interpretation |
|-----------|-----------------|----------------|
| Score Differential | **1.47-1.49** | Dominant predictor; each point increases log-odds by ~1.5 |
| Minutes Remaining | -0.06 to -0.07 | More time = slightly lower win prob (holding score constant) |
| Adjusted Yardline | -0.13 to -0.14 | Better field position increases win probability |
| Down | -0.13 to -0.14 | Later downs slightly decrease win probability |
| Score/Min | **2.38-3.04** | Score differential per minute (captures urgency) |

#### Team Strength Hierarchy

**Top 5 Strongest Teams** (Enhanced Model):
1. Philadelphia Eagles (PHI): α ≈ 1.36
2. Kansas City Chiefs (KC): α ≈ 1.23
3. Detroit Lions (DET): α ≈ 1.12
4. Buffalo Bills (BUF): α ≈ 1.06
5. San Francisco 49ers (SF): α ≈ 0.75

**Bottom 5 Teams**:
1. New York Giants (NYG): α ≈ -1.34
2. Arizona Cardinals (ARI): α ≈ -1.09
3. Carolina Panthers (CAR): α ≈ -1.33

#### Home Field Advantage

**Base Model**: Fixed γ = 0.26 (shared across all teams)

**Enhanced Model**: Team-specific home advantages (σ_home = 0.42)

**Strongest Home Field Advantages**:
1. Cleveland Browns (CLE): δ ≈ 0.72
2. Carolina Panthers (CAR): δ ≈ 0.72
3. Denver Broncos (DEN): δ ≈ 0.61

**Weakest/Negative**:
1. Detroit Lions (DET): δ ≈ -0.84
2. Indianapolis Colts (IND): δ ≈ -0.57
3. Seattle Seahawks (SEA): δ ≈ -0.56

### Scenario Analysis

We tested the model across three representative game situations:

#### **Scenario 1: Moderate Challenge**
*10 min left, down by 6, ball at own 30, 2nd & 10*
- **Top Teams (Home)**: PHI (0.70), BUF (0.69), KC (0.67)
- **Home Advantage Effect**: DEN (+0.17), CLE (+0.17), GB (+0.15)

#### **Scenario 2: Extreme Adversity**
*4 min left, down by 8, ball at own 10, 4th & 25*
- **Top Teams (Home)**: PHI (0.38), BUF (0.35), KC (0.33)
- **Home Advantage Effect**: Diminished (max 0.11) - context matters

#### **Scenario 3: Highly Favorable**
*2 min left, down by 5, ball at opponent's 10, 1st & 5*
- **Win Probability**: All teams >0.95
- **Interpretation**: Game situation dominates team effects

### Home Advantage vs. Fan Attendance

Exploratory analysis reveals a **modest positive correlation**:
- **Kendall's τ = 0.217** (p = 0.089)
- Teams with higher attendance *tend* to have stronger home advantages
- Not statistically significant at α = 0.05, but suggestive
- Other factors likely contribute: altitude (DEN), climate, travel distance

---

## 🚀 Technical Implementation

### Project Structure

```
NFL_win_probability_Bayesian/
├── scripts/
│   ├── data_processing.py      # Data download, cleaning, EDA
│   ├── model_building.py        # Both Bayesian models with NUTS
│   ├── evaluation.py            # Metrics, visualization, scenario analysis
│   ├── main.py                  # End-to-end pipeline orchestration
│   └── README.md                # Technical documentation
├── notebooks/
│   └── nfl_win_probability_bayesian.ipynb  # Original research notebook
├── requirements.txt             # Core dependencies
├── requirements-gpu.txt         # GPU-accelerated JAX
├── requirements-dev.txt         # Development tools
└── README.md                    # This file
```

### Quick Start

```bash
# 1. Clone and setup
cd /projects/NFL_win_probability_Bayesian
python3 -m venv venv
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements-gpu.txt  # For GPU
# OR
pip install -r requirements.txt      # For CPU

# 3. Run complete pipeline
python scripts/main.py

# 4. Custom configuration
python scripts/main.py \
  --years 2023,2024 \
  --num-warmup 1000 \
  --num-samples 1000 \
  --platform gpu \
  --output-dir outputs
```

### Key Technologies

- **NumPyro**: Probabilistic programming with JAX
- **JAX**: GPU-accelerated automatic differentiation
- **Pandas/NumPy**: Data manipulation
- **Scikit-learn**: Preprocessing, metrics
- **Matplotlib/Seaborn**: Visualization
- **ArviZ**: Bayesian diagnostics

---

## 📉 Limitations & Future Work

### Current Limitations

1. **Conditional Independence**: Assumes plays are independent
   - Ignores momentum, play sequencing, clock management

2. **Fixed Covariates**: Only 7 game-state features
   - Missing: timeouts, penalties, formations, personnel packages

3. **No Temporal Dynamics**: Static team effects across seasons
   - Could incorporate injuries, roster changes, momentum

4. **Wide Credible Intervals**: Some team-specific effects have large uncertainty
   - More data or stronger priors could help

5. **Prior Sensitivity**: Weakly informative priors used
   - Robust sensitivity analysis could strengthen conclusions

### Future Directions

1. **Sequential Models**: Hidden Markov Models for drive-based dynamics
2. **Player-Level Data**: Incorporate quarterback, skill position effects
3. **External Factors**: Weather, travel distance, rest days
4. **Causal Inference**: Disentangle causal effects of home advantage
5. **Real-Time Deployment**: Streaming inference for live games
6. **Attendance Analysis**: Deeper investigation of crowd effects with noise levels, stadium capacity

---

## 📚 References & Citations

This work builds upon:

1. **Baio & Blangiardo (2010)**: Bayesian hierarchical models for football
2. **Gelman et al. (2013)**: *Bayesian Data Analysis* (3rd ed.)
3. **Lock & Nettleton (2014)**: Win probability using Random Forests
4. **nflverse**: Open-source NFL data repository

**Data Source**: [nflverse-data](https://github.com/nflverse/nflverse-data)

---

## 👥 Contributors

- **Yeonsoo Lim** - Johns Hopkins University ([ylim18@jh.edu](mailto:ylim18@jh.edu))
- **Geonwoo Shin** - Johns Hopkins University ([gshin6@jh.edu](mailto:gshin6@jh.edu))
- **Seunghoon Han** - Johns Hopkins University ([shan101@jh.edu](mailto:shan101@jh.edu))

---

## 📄 License

This project is available for educational and research purposes. Please cite appropriately if using this work.

---

## 🙏 Acknowledgments

- **nflverse** for providing comprehensive NFL data
- **NumPyro/JAX** teams for excellent probabilistic programming tools
- **Johns Hopkins University** for computational resources and guidance

---
