"""Statistical utilities for paired retrieval evaluation."""

import numpy as np


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Adjust p-values for multiple comparisons with the Holm method."""
    adjusted = {}
    running = 0.0
    for i, (name, pvalue) in enumerate(sorted(pvalues.items(), key=lambda item: item[1])):
        running = max(running, min(1.0, (len(pvalues) - i) * pvalue))
        adjusted[name] = running
    return adjusted


def aggregate_by_intent(
    per_query: dict[str, float],
    intent_of: dict[str, str],
) -> dict[str, float]:
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for query_id, value in per_query.items():
        if query_id not in intent_of:
            raise ValueError(f"Missing intent for query {query_id!r}")
        intent_id = intent_of[query_id]
        totals[intent_id] = totals.get(intent_id, 0.0) + value
        counts[intent_id] = counts.get(intent_id, 0) + 1
    return {intent: total / counts[intent] for intent, total in totals.items()}


def paired_differences(
    system: dict[str, float],
    baseline: dict[str, float],
) -> list[float]:
    if system.keys() != baseline.keys():
        raise ValueError("System and baseline keys must be identical")
    return [system[key] - baseline[key] for key in sorted(system)]


def sign_flip_test(
    differences: list[float],
    permutations: int = 10_000,
    seed: int = 0,
) -> float:
    if not differences:
        raise ValueError("At least one difference is required")
    if permutations <= 0:
        raise ValueError("permutations must be positive")
    values = np.asarray(differences, dtype=float)
    if np.all(values == 0):
        return 1.0
    observed = abs(float(np.mean(values)))
    rng = np.random.default_rng(seed)
    extreme = 0
    completed = 0
    batch_size = 1_000
    while completed < permutations:
        batch = min(batch_size, permutations - completed)
        signs = rng.integers(0, 2, size=(batch, len(values))) * 2 - 1
        permuted_means = np.mean(signs * values, axis=1)
        extreme += int(np.count_nonzero(
            np.abs(permuted_means) >= observed - 1e-12,
        ))
        completed += batch
    return (1 + extreme) / (permutations + 1)


def bootstrap_ci(
    differences: list[float],
    resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    if not differences:
        raise ValueError("At least one difference is required")
    if resamples <= 0:
        raise ValueError("resamples must be positive")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    values = np.asarray(differences, dtype=float)
    rng = np.random.default_rng(seed)
    means: list[np.ndarray] = []
    completed = 0
    batch_size = 1_000
    while completed < resamples:
        batch = min(batch_size, resamples - completed)
        indices = rng.integers(0, len(values), size=(batch, len(values)))
        means.append(np.mean(values[indices], axis=1))
        completed += batch
    lower, upper = np.percentile(
        np.concatenate(means),
        [100 * alpha / 2, 100 * (1 - alpha / 2)],
    )
    return float(lower), float(upper)
