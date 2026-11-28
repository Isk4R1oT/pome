"""Provider honesty rating: public score from the receipt registry.

Every receipt the registry signs is a data point: tier, operator, whether
canaries were involved. The rating aggregates them per operator so users can
pick providers by track record, not promises. Score is transparent and
recomputable from the public log — we publish the formula, not just the number.

Counters live in the storage layer (memory or Postgres); score_of is the
single implementation of the formula for all backends.
"""

from __future__ import annotations

WEIGHTS = {"VERIFIED-FULL": 1.0, "VERIFIED-SOFT": 1.0, "DEGRADED": 0.5, "REJECTED": 0.0}


def score_of(
    *, total: int, verified: int, degraded: int, canary_total: int, canary_failed: int
) -> float:
    """0..100 from raw counters. Verified share dominates; canary failures cut
    the score multiplicatively: 1 failed of N canaries leaves a factor 1 - 1/N."""
    if total == 0:
        return 0.0
    base = verified * WEIGHTS["VERIFIED-SOFT"] + degraded * WEIGHTS["DEGRADED"]
    share = base / total
    if canary_total and canary_failed / canary_total > 0:
        share *= max(0.0, 1.0 - canary_failed / canary_total)
    return round(share * 100, 1)
