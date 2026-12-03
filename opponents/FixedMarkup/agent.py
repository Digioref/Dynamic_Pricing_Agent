"""Sparring opponent: static 'k x cost' pricing with buy-to-target stocking.

Local testing only.  A reasonable naive strategy: keep `target_units` of each
good, bid 10% over reserve, list at `price_mult` x material cost.
"""

from __future__ import annotations

from dme_simulator.agents import AssemblyOrder, BaseAgent, Bid, Decision, Listing, Observation
from dme_simulator.config import GoodsConfig


class FixedMarkupAgent(BaseAgent):
    def __init__(self, price_mult: float = 5.0, target_units: int = 3) -> None:
        self.price_mult = price_mult
        self.target_units = target_units

    def decide(self, state: Observation, goods_config: GoodsConfig) -> Decision:
        lots = {lot.good: lot for lot in state.auction_lots}
        unit = {m: lots[m].reserve_price for m in lots}
        recipe_for = {}
        for name, recipe in goods_config.recipes.items():
            recipe_for.setdefault(recipe.output_good, (name, recipe))

        want: dict[str, int] = {}
        assembly = []
        listings = []
        for good, (name, recipe) in recipe_for.items():
            missing = max(0, self.target_units - state.inventory.get(good, 0))
            assembly.append(AssemblyOrder(name, missing))
            for m, q in recipe.inputs.items():
                want[m] = want.get(m, 0) + q * missing
            cost = sum(unit.get(m, 0.0) * q for m, q in recipe.inputs.items())
            listings.append(
                Listing(good, int(state.inventory.get(good, 0) + missing), float(max(cost, 1.0) * self.price_mult))
            )
        bids = []
        for material, lot in lots.items():
            quantity = want.get(material, 0) - state.inventory.get(material, 0)
            if quantity > 0:
                bids.append(Bid(material, int(quantity), float(lot.reserve_price * 1.1 + 0.01)))
        return Decision(bids=bids, assembly=assembly, listings=listings)
