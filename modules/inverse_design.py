"""
Inverse Design Module: uses a Genetic Algorithm (DEAP) to find
feature configurations that achieve a target hardness.
Uses engineered features matching training pipeline.
"""

import numpy as np
import pandas as pd
import random
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.helpers import FEATURE_NAMES
from data.data_pipeline import engineer_features, ALL_FEATURE_NAMES

try:
    from deap import base, creator, tools, algorithms
    DEAP_AVAILABLE = True
except ImportError:
    DEAP_AVAILABLE = False


def _setup_deap():
    """Initialize DEAP creator classes (safe for repeated calls)."""
    if not hasattr(creator, "FitnessMin"):
        creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
    if not hasattr(creator, "Individual"):
        creator.create("Individual", list, fitness=creator.FitnessMin)


def _predict_from_raw(raw_features: dict, models, scaler):
    """Predict hardness from raw features using engineered pipeline."""
    raw_df = pd.DataFrame([raw_features])
    full_df = engineer_features(raw_df)
    X_raw = full_df[ALL_FEATURE_NAMES].values
    X_scaled = scaler.transform(X_raw)
    preds = [model.predict(X_scaled)[0] for model in models.values()]
    return float(np.mean(preds))


def inverse_design(
    target_hardness: float,
    models: dict,
    scaler,
    feature_bounds: dict,
    locked_features: dict = None,
    population_size: int = 100,
    generations: int = 50,
    cx_prob: float = 0.7,
    mut_prob: float = 0.2,
    n_solutions: int = 5,
    random_seed: int = 42,
):
    """
    Run genetic algorithm to find feature configurations for a target hardness.

    Args:
        target_hardness: desired Mohs hardness value
        models: dict of trained models
        scaler: fitted StandardScaler
        feature_bounds: dict of {feature_name: (min, max)} for raw features
        locked_features: dict of {feature_name: fixed_value} (optional)
        population_size: GA population size
        generations: number of GA generations
        cx_prob: crossover probability
        mut_prob: mutation probability
        n_solutions: number of top solutions to return
        random_seed: random seed for reproducibility

    Returns:
        list of dicts, each with:
            - features: dict of raw feature values
            - predicted_hardness: float
            - error: absolute error from target
    """
    if not DEAP_AVAILABLE:
        raise ImportError("DEAP library is required for inverse design. Install with: pip install deap")

    random.seed(random_seed)
    np.random.seed(random_seed)

    _setup_deap()

    locked = locked_features or {}
    bounds = [(feature_bounds[f][0], feature_bounds[f][1]) for f in FEATURE_NAMES]

    def evaluate(individual):
        """Fitness: |predicted - target|"""
        features = {}
        for i, fname in enumerate(FEATURE_NAMES):
            if fname in locked:
                features[fname] = locked[fname]
                individual[i] = locked[fname]
            else:
                features[fname] = individual[i]

        pred_h = _predict_from_raw(features, models, scaler)
        error = abs(pred_h - target_hardness)
        return (error,)

    def create_individual():
        ind = []
        for i, fname in enumerate(FEATURE_NAMES):
            if fname in locked:
                ind.append(locked[fname])
            else:
                lo, hi = bounds[i]
                ind.append(random.uniform(lo, hi))
        return creator.Individual(ind)

    toolbox = base.Toolbox()
    toolbox.register("individual", create_individual)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("evaluate", evaluate)
    toolbox.register("mate", tools.cxBlend, alpha=0.5)

    def mutate(individual, indpb=0.2):
        for i in range(len(individual)):
            if FEATURE_NAMES[i] in locked:
                continue
            if random.random() < indpb:
                lo, hi = bounds[i]
                individual[i] = random.gauss(individual[i], (hi - lo) * 0.1)
                individual[i] = max(lo, min(hi, individual[i]))
        return (individual,)

    toolbox.register("mutate", mutate)
    toolbox.register("select", tools.selTournament, tournsize=3)

    pop = toolbox.population(n=population_size)

    # Run GA
    algorithms.eaSimple(
        pop, toolbox,
        cxpb=cx_prob,
        mutpb=mut_prob,
        ngen=generations,
        verbose=False,
    )

    # Collect and rank all solutions
    results = []
    seen = set()
    for ind in pop:
        features = {FEATURE_NAMES[i]: round(ind[i], 4) for i in range(len(FEATURE_NAMES))}

        key = tuple(round(v, 2) for v in ind)
        if key in seen:
            continue
        seen.add(key)

        pred_h = _predict_from_raw(features, models, scaler)

        results.append({
            "features": features,
            "predicted_hardness": round(pred_h, 2),
            "error": round(abs(pred_h - target_hardness), 3),
        })

    results.sort(key=lambda x: x["error"])
    return results[:n_solutions]
