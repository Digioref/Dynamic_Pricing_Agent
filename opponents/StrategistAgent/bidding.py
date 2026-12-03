"""Bid shading for the pay-your-bid raw-material auction.

One `MaterialBidder` per raw material keeps a markup ``mu`` over the published
reserve price:

* full fill   -> decay ``mu`` (we probably paid more than needed), but never
  below a level at which we were recently outbid (+ a margin);
* partial fill -> raise ``mu`` in proportion to the shortfall;
* zero fill    -> jump ``mu`` up multiplicatively (someone bids far above us);
* if the whole market log is visible, never sit below the best rival price
  that beat us.

Overpaying costs a little per unit; being outbid costs whole products, so the
steps are deliberately asymmetric.
"""

from __future__ import annotations


class MaterialBidder:
    def __init__(self, params: dict) -> None:
        self.params = params
        self.mu = 0.0
        self.short = 0.0  # EMA of the unfilled fraction of our bids
        self.last_qty = 0
        self.last_price = 0.0
        self.last_reserve = 0.0
        self.fails: list[tuple[int, float]] = []  # (turn, mu that was outbid)

    def update(self, turn: int, won: int, rival_best: float | None = None) -> None:
        """Learn from last turn's fill; call once per turn before quoting."""
        if self.last_qty <= 0:
            return
        p = self.params
        fill = min(1.0, max(0.0, won / self.last_qty))
        shortfall = 1.0 - fill
        self.short = 0.6 * self.short + 0.4 * shortfall
        if shortfall > 1e-9:
            self.fails.append((turn, self.mu))
            if fill <= 1e-9:
                self.mu = max(
                    self.mu * float(p["jump_mult"]) + float(p["jump_abs"]),
                    self.mu + 1.5 * float(p["up_step"]),
                )
            else:
                self.mu += float(p["up_step"]) * (0.5 + shortfall)
            if rival_best is not None and self.last_reserve > 0:
                self.mu = max(self.mu, rival_best / self.last_reserve - 1.0 + float(p["fail_margin"]))
        else:
            self.mu = max(0.0, self.mu * float(p["down_mult"]) - float(p["down_abs"]))
        memory = int(p["fail_memory"])
        self.fails = [(t, m) for t, m in self.fails if turn - t <= memory]
        if self.fails:
            self.mu = max(self.mu, max(m for _, m in self.fails) + float(p["fail_margin"]))
        self.mu = min(self.mu, float(p["mu_max"]))

    def quote(self, reserve: float) -> float:
        """Uncapped bid price per unit for this turn."""
        p = self.params
        tick = float(p["tick_abs"]) + float(p["tick_rel"]) * reserve
        return reserve * (1.0 + self.mu) + tick
