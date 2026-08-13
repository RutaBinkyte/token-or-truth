"""Small stats helpers for the CV analysis — Wilson CI + two-proportion z."""

from __future__ import annotations

import math
from typing import Optional, Tuple

from scipy.stats import norm


def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[Optional[float], Optional[float]]:
    """Wilson score interval for a binomial proportion. (None, None) if n==0."""
    if n == 0:
        return None, None
    p = k / n
    denom = 1 + z ** 2 / n
    center = p + z ** 2 / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2))
    return ((center - half) / denom, (center + half) / denom)


def rate_str(k: int, n: int) -> str:
    if n == 0:
        return "n/a (n=0)"
    p = k / n
    lo, hi = wilson_ci(k, n)
    return f"{k}/{n} = {p:.1%} [{lo:.1%}, {hi:.1%}]"


def two_prop_z(k1: int, n1: int, k2: int, n2: int) -> Tuple[Optional[float], Optional[float]]:
    """Two-proportion z-test (pooled). Returns (z, two_sided_p). (None, None) if degenerate."""
    if n1 == 0 or n2 == 0:
        return None, None
    p1, p2 = k1 / n1, k2 / n2
    p_pool = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
    if se == 0:
        return (0.0, 1.0) if p1 == p2 else (float("inf"), 0.0)
    z = (p1 - p2) / se
    p = 2 * (1 - norm.cdf(abs(z)))
    return z, p
