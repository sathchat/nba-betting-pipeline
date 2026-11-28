# NBA Market Lab
### NBA Game Prediction & Statistical Modeling Pipeline

An end-to-end NBA analytics project focused on predicting game outcomes, point margins, and total scores using historical data, engineered features, and machine learning.

The project explores how team performance, historical trends, and predictive modeling can be combined to produce and evaluate NBA game forecasts.

**[View the project on my portfolio](https://sathchat.github.io/projects/nba/)**

## Project Overview

NBA Market Lab is an ongoing predictive modeling project built around three questions:

1. How accurately can historical NBA data predict game outcomes?
2. Which features and modeling approaches provide the most reliable forecasts?
3. How can those forecasts eventually be compared against sportsbook markets?

Rather than evaluating models using only random train/test splits, the project emphasizes chronological validation to better reflect the conditions under which real predictions would be made.

## Technical Approach

**Technologies:** Python, DuckDB, Pandas, XGBoost, SQL, Git

### 1. Data Preparation

Historical NBA game and team-level information is processed into a structured analytical dataset.

The pipeline includes data cleaning, chronological organization, and feature preparation for predictive modeling.

### 2. Feature Engineering

Predictive features include:

- Elo-based team strength ratings
- Historical team performance
- Rolling and prior-game statistics
- Team and matchup characteristics
- Features designed to avoid using information unavailable before a game

### 3. Predictive Modeling

The project uses machine learning to investigate three related targets:

| Target | Modeling objective |
|---|---|
| Game outcome | Predict the probability of a team winning |
| Point margin | Predict the difference between team scores |
| Total points | Predict combined game scoring |

XGBoost is among the primary modeling approaches evaluated.

### 4. Historical Backtesting

Models are evaluated chronologically, using earlier seasons to generate predictions for later games.

This helps assess generalization across seasons and reduces the risk of overly optimistic performance estimates from random data splitting.

## Model Evaluation

A historical walk-forward evaluation across the 2020–2024 seasons produced the following results for the selected core model.

| Metric | Result |
|---|---:|
| Games evaluated | 5,993 |
| Win probability log loss | 0.6255 |
| Point margin MAE | 10.84 points |
| Total points MAE | 15.00 points |

These metrics describe historical predictive performance, not betting profitability.

The project also includes a separate 2025–26 held-out evaluation period.

## Project Architecture

The modeling workflow follows this general structure:

```text
Historical NBA Data
        |
        v
Data Cleaning & Storage
        |
        v
Feature Engineering
        |
        v
Model Training
        |
        v
Chronological Backtesting
        |
        v
Prediction Evaluation
        |
        v
Future Market Comparison
```

DuckDB supports structured analytical data storage, while Python handles feature generation, modeling, and evaluation.

## Interactive Website

The project is also featured on my personal website:

**[NBA Market Lab — Project Overview](https://sathchat.github.io/projects/nba/)**

The website includes an interactive NBA Schedule Builder for organizing game inputs.

The website and modeling repository are maintained separately. The browser-based tool does not currently execute the Python models or automatically retrieve their predictions.

## Current Limitations

The project is an active research and development effort.

- Historical sportsbook odds have not yet been incorporated into a complete market-based evaluation.
- Predictive accuracy does not establish the existence of profitable betting opportunities.
- Model performance may change across seasons as team composition and league conditions evolve.
- Further calibration, uncertainty estimation, and external validation are needed.

## Future Development

Planned research directions include:

- Comparing alternative probability distributions for NBA scoring
- Evaluating predictive uncertainty and interval coverage
- Improving win probability calibration
- Integrating historical sportsbook odds
- Measuring model performance against market-implied probabilities
- Publishing selected model outputs to the NBA Market Lab website

## Project Status

**Active development — research and experimentation**

This repository documents the modeling process, experiments, and evaluation results as the project evolves.

The goal is to build a reproducible and statistically defensible NBA prediction system, with an emphasis on understanding model behavior rather than simply producing game picks.

---

*This project is for analytical research and educational purposes. Historical predictive results do not guarantee future performance or profitability.*