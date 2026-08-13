"""
Distribution computation utilities for GeoPersona.

Provides functions for normalizing, merging, comparing, and testing
probability distributions derived from Census data. Uses only the
Python standard library (math, collections, typing).
"""

import math
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple, Union

# Type alias for a probability distribution: category label -> probability
Distribution = Dict[str, float]


def normalize_distribution(
    counts: Dict[str, Union[int, float]],
    pseudocount: float = 0.0,
    min_probability: float = 0.0,
) -> Distribution:
    """
    Convert raw counts (or unnormalized weights) into a probability distribution
    that sums to 1.0.

    Args:
        counts: Mapping from category labels to raw counts or weights.
            Negative values are treated as zero.
        pseudocount: Additive smoothing constant (Laplace smoothing). Added to
            every category before normalization. Use pseudocount > 0 to avoid
            zero probabilities, which cause problems with KL divergence and
            log-likelihood computations. Default 0.0 (no smoothing).
        min_probability: Floor for each category's probability. After
            normalization, any category below this floor is raised to it
            and the remaining mass is redistributed proportionally. Useful
            for ensuring every category is sampable. Default 0.0.

    Returns:
        Dictionary mapping category labels to probabilities summing to 1.0.
        Returns empty dict if counts is empty.

    Raises:
        ValueError: If all counts are zero/negative and pseudocount is 0,
            making normalization impossible (division by zero).

    Examples:
        >>> normalize_distribution({"A": 30, "B": 70})
        {"A": 0.3, "B": 0.7}
        >>> normalize_distribution({"A": 0, "B": 0}, pseudocount=1.0)
        {"A": 0.5, "B": 0.5}
    """
    if not counts:
        return {}

    # Apply pseudocount and clamp negatives
    smoothed = {
        k: max(0.0, float(v)) + pseudocount for k, v in counts.items()
    }
    total = sum(smoothed.values())

    if total <= 0.0:
        raise ValueError(
            "Cannot normalize distribution: all counts are zero or negative "
            "and pseudocount is 0. Provide a positive pseudocount for "
            "Laplace smoothing."
        )

    # First pass: normalize
    dist = {k: v / total for k, v in smoothed.items()}

    # Second pass: apply minimum probability floor if specified
    if min_probability > 0.0:
        n_categories = len(dist)
        max_floor = 1.0 / n_categories
        effective_floor = min(min_probability, max_floor)

        below_floor = {}
        above_floor = {}
        for k, p in dist.items():
            if p < effective_floor:
                below_floor[k] = p
            else:
                above_floor[k] = p

        if below_floor and above_floor:
            deficit = sum(effective_floor - p for p in below_floor.values())
            above_total = sum(above_floor.values())

            for k in below_floor:
                dist[k] = effective_floor
            for k in above_floor:
                dist[k] = above_floor[k] * (1.0 - len(below_floor) * effective_floor) / above_total

            # Re-normalize to handle floating point drift
            final_total = sum(dist.values())
            if abs(final_total - 1.0) > 1e-10:
                dist = {k: v / final_total for k, v in dist.items()}

    return dist


def merge_distributions(
    distributions: List[Distribution],
    weights: Optional[List[float]] = None,
    method: str = "weighted_average",
) -> Distribution:
    """
    Combine multiple probability distributions into one.

    Useful for:
    - Averaging Census distributions from adjacent block groups
    - Combining distributions from multiple data sources
    - Blending geographic prior with a uniform prior

    Args:
        distributions: List of probability distributions to merge. Each must
            sum to ~1.0. They do not need to have the same keys -- missing
            keys are treated as probability 0.
        weights: Relative importance weights for each distribution. If None,
            all distributions are weighted equally. Weights are normalized
            internally so they need not sum to 1.
        method: Merge strategy. Options:
            - "weighted_average" (default): Weighted arithmetic mean of
              probabilities. Result is a valid distribution.
            - "geometric": Weighted geometric mean, then re-normalized.
              Emphasizes agreement between sources (product-of-experts).
            - "max": Take the maximum probability for each category across
              all distributions, then re-normalize.

    Returns:
        Merged distribution (sums to 1.0).

    Raises:
        ValueError: If distributions list is empty or weights length
            does not match distributions length.
    """
    if not distributions:
        raise ValueError("Cannot merge empty list of distributions.")

    if weights is None:
        weights = [1.0] * len(distributions)
    elif len(weights) != len(distributions):
        raise ValueError(
            f"weights length ({len(weights)}) must match distributions "
            f"length ({len(distributions)})."
        )

    # Normalize weights
    w_total = sum(weights)
    if w_total <= 0.0:
        raise ValueError("Sum of weights must be positive.")
    norm_weights = [w / w_total for w in weights]

    # Collect all keys
    all_keys = set()
    for d in distributions:
        all_keys.update(d.keys())

    if method == "weighted_average":
        merged = {}
        for key in all_keys:
            merged[key] = sum(
                w * d.get(key, 0.0)
                for w, d in zip(norm_weights, distributions)
            )
        return merged

    elif method == "geometric":
        merged = {}
        epsilon = 1e-12  # avoid log(0)
        for key in all_keys:
            log_sum = sum(
                w * math.log(d.get(key, 0.0) + epsilon)
                for w, d in zip(norm_weights, distributions)
            )
            merged[key] = math.exp(log_sum)

        total = sum(merged.values())
        if total > 0:
            merged = {k: v / total for k, v in merged.items()}
        return merged

    elif method == "max":
        merged = {}
        for key in all_keys:
            merged[key] = max(d.get(key, 0.0) for d in distributions)
        total = sum(merged.values())
        if total > 0:
            merged = {k: v / total for k, v in merged.items()}
        return merged

    else:
        raise ValueError(
            f"Unknown merge method '{method}'. "
            "Use 'weighted_average', 'geometric', or 'max'."
        )


def kl_divergence(
    p: Distribution,
    q: Distribution,
    epsilon: float = 1e-12,
    symmetric: bool = False,
) -> float:
    """
    Compute the Kullback-Leibler divergence D_KL(P || Q).

    Measures how much distribution P diverges from reference distribution Q.
    D_KL(P || Q) >= 0, with equality iff P == Q.

    Used in GeoPersona to:
    - Measure how different a block group's distribution is from the national average
    - Validate that sampled personas match the target Census distribution
    - Compare distributions between neighboring block groups

    Args:
        p: "True" or target distribution.
        q: "Reference" or approximating distribution.
        epsilon: Small constant added to q to prevent log(0). Default 1e-12.
            Categories present in p but absent in q get probability epsilon.
        symmetric: If True, compute the symmetric KL divergence (Jensen-Shannon
            style): 0.5 * D_KL(P||M) + 0.5 * D_KL(Q||M) where M = 0.5*(P+Q).
            This is a proper distance metric (bounded, symmetric). Default False.

    Returns:
        KL divergence in nats (natural log). Non-negative.
        For symmetric=True, returns Jensen-Shannon divergence.

    Raises:
        ValueError: If p is empty.

    Notes:
        D_KL is not symmetric: D_KL(P||Q) != D_KL(Q||P) in general.
        Use symmetric=True for a symmetric, bounded metric.
    """
    if not p:
        raise ValueError("Distribution p must not be empty.")

    if symmetric:
        # Jensen-Shannon divergence
        all_keys = set(p.keys()) | set(q.keys())
        m = {k: 0.5 * (p.get(k, 0.0) + q.get(k, 0.0)) for k in all_keys}
        return 0.5 * kl_divergence(p, m, epsilon=epsilon) + \
               0.5 * kl_divergence(q, m, epsilon=epsilon)

    divergence = 0.0
    for category, p_val in p.items():
        if p_val <= 0.0:
            continue
        q_val = q.get(category, 0.0) + epsilon
        divergence += p_val * math.log(p_val / q_val)

    return max(0.0, divergence)


def chi_squared_test(
    observed: Dict[str, Union[int, float]],
    expected: Distribution,
    total_count: Optional[int] = None,
) -> Tuple[float, float, int]:
    """
    Perform a chi-squared goodness-of-fit test.

    Tests whether observed counts are consistent with a given expected
    probability distribution. Used in GeoPersona to validate that a
    batch of sampled personas matches the Census target distribution.

    Args:
        observed: Observed counts per category. If these are already
            proportions (summing to ~1.0), set total_count to the actual
            sample size.
        expected: Expected probability distribution (must sum to ~1.0).
        total_count: If provided, treat observed values as proportions
            and multiply by total_count to get expected counts.
            If None, observed values are taken as raw counts and
            expected counts are computed from expected * sum(observed).

    Returns:
        Tuple of (chi_squared_statistic, p_value, degrees_of_freedom).
        p_value is computed using the Wilson-Hilferty approximation to
        the chi-squared CDF (no scipy needed).

    Raises:
        ValueError: If observed and expected have no overlapping categories.

    Notes:
        The Wilson-Hilferty normal approximation is used for the p-value
        since we only use the standard library. It is accurate to ~0.001
        for df >= 3. For df < 3, the approximation is less precise but
        still useful for screening.
    """
    # Determine the set of categories to test
    all_keys = set(observed.keys()) & set(expected.keys())
    if not all_keys:
        raise ValueError(
            "No overlapping categories between observed and expected."
        )

    # Get total observations
    if total_count is not None:
        n = total_count
    else:
        n = sum(observed.get(k, 0) for k in all_keys)

    if n <= 0:
        raise ValueError("Total count must be positive.")

    # Compute chi-squared statistic
    chi2 = 0.0
    for key in all_keys:
        obs = observed[key] if total_count is None else observed[key] * total_count
        exp = expected[key] * n
        if exp > 0:
            chi2 += (obs - exp) ** 2 / exp

    df = len(all_keys) - 1
    if df <= 0:
        return (chi2, 1.0, max(df, 0))

    # Compute p-value using Wilson-Hilferty approximation
    # P(X > chi2) where X ~ chi2(df)
    p_value = _chi2_survival(chi2, df)

    return (chi2, p_value, df)


def _chi2_survival(x: float, df: int) -> float:
    """
    Approximate the survival function P(X > x) for X ~ chi-squared(df).

    Uses the Wilson-Hilferty cube-root transformation to approximate
    the chi-squared distribution with a normal distribution.

    For df >= 1 and x >= 0.
    """
    if x <= 0.0:
        return 1.0
    if df <= 0:
        return 0.0

    # Wilson-Hilferty transformation: transform chi2 to ~N(0,1)
    k = float(df)
    z = ((x / k) ** (1.0 / 3.0) - (1.0 - 2.0 / (9.0 * k))) / math.sqrt(
        2.0 / (9.0 * k)
    )

    # Standard normal survival function using error function approximation
    return _normal_survival(z)


def _normal_survival(z: float) -> float:
    """
    Approximate P(Z > z) for Z ~ N(0,1).

    Uses the Abramowitz and Stegun rational approximation (formula 26.2.17).
    Accurate to ~1e-5.
    """
    if z < -8.0:
        return 1.0
    if z > 8.0:
        return 0.0

    # For negative z, use symmetry
    if z < 0:
        return 1.0 - _normal_survival(-z)

    # Abramowitz and Stegun approximation constants
    b0 = 0.2316419
    b1 = 0.319381530
    b2 = -0.356563782
    b3 = 1.781477937
    b4 = -1.821255978
    b5 = 1.330274429

    t = 1.0 / (1.0 + b0 * z)
    phi = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)

    survival = phi * t * (b1 + t * (b2 + t * (b3 + t * (b4 + t * b5))))
    return max(0.0, min(1.0, survival))


def distribution_summary(dist: Distribution) -> Dict[str, float]:
    """
    Compute summary statistics for a probability distribution.

    Args:
        dist: Probability distribution.

    Returns:
        Dict with:
        - "entropy": Shannon entropy in nats
        - "max_probability": highest probability value
        - "min_probability": lowest probability value
        - "n_categories": number of categories
        - "effective_categories": exp(entropy), a measure of how many
          categories carry meaningful weight
        - "uniformity": ratio of entropy to max possible entropy (1.0 = uniform)
    """
    if not dist:
        return {
            "entropy": 0.0,
            "max_probability": 0.0,
            "min_probability": 0.0,
            "n_categories": 0,
            "effective_categories": 0.0,
            "uniformity": 0.0,
        }

    n = len(dist)
    values = list(dist.values())

    entropy = 0.0
    for p in values:
        if p > 0:
            entropy -= p * math.log(p)

    max_entropy = math.log(n) if n > 1 else 1.0

    return {
        "entropy": entropy,
        "max_probability": max(values),
        "min_probability": min(values),
        "n_categories": n,
        "effective_categories": math.exp(entropy) if entropy > 0 else 1.0,
        "uniformity": entropy / max_entropy if max_entropy > 0 else 1.0,
    }


def validate_distribution(
    dist: Distribution,
    tolerance: float = 1e-6,
) -> Tuple[bool, List[str]]:
    """
    Check that a distribution is valid (non-negative, sums to 1.0).

    Args:
        dist: Distribution to validate.
        tolerance: Acceptable deviation from sum=1.0.

    Returns:
        Tuple of (is_valid, list_of_error_messages).
    """
    errors = []

    if not dist:
        errors.append("Distribution is empty.")
        return (False, errors)

    total = 0.0
    for key, prob in dist.items():
        if prob < 0.0:
            errors.append(
                f"Negative probability for '{key}': {prob}"
            )
        total += prob

    if abs(total - 1.0) > tolerance:
        errors.append(
            f"Distribution sums to {total:.8f}, expected 1.0 "
            f"(tolerance={tolerance})."
        )

    return (len(errors) == 0, errors)
