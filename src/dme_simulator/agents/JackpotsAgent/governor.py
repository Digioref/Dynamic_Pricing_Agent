"""Cash floor (off by default: c_kappa = 0).

Spending is the only cash outflow, so planned spend <= cash - floor guarantees
final cash >= floor.  floor = S*(1 - kappa_N) + psi*max(0, peak - S),
kappa_N = clip(c_kappa / sqrt(N), lo, hi): a small loss allowance in big fields
and a larger one in small fields.  The agent always allows reinvesting recent
sales revenue, so the floor cannot freeze a long game.
"""

from __future__ import annotations

import math


def kappa_for(n_teams: int, c_kappa: float, lo: float = 0.02, hi: float = 0.3) -> float:
    if c_kappa <= 0.0:
        return math.inf  # governor off
    return min(max(c_kappa / math.sqrt(max(n_teams, 1)), lo), hi)


def cash_floor(start: float, peak: float, kappa: float, psi: float) -> float:
    if not math.isfinite(kappa):
        return -math.inf
    return start * (1.0 - kappa) + psi * max(0.0, peak - start)
