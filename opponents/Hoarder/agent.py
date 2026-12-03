"""Sparring opponent: corners the scarcest material with aggressive bids.

Local testing only (not a submission).  It bids `markup`x reserve for the whole
lot of the material with the least supply per unit of recipe demand, buys a
few units of everything else, builds the most valuable recipes first and
lists at a fixed multiple of material cost.
"""

from __future__ import annotations

from dme_simulator.agents import AssemblyOrder, BaseAgent, Bid, Decision, Listing, Observation
from dme_simulator.config import GoodsConfig


class HoarderAgent(BaseAgent):
    def __init__(self, markup: float = 2.0, price_mult: float = 6.0, target_units: int = 4) -> None:
        self.markup = markup
        self.price_mult = price_mult
        self.target_units = target_units

    def decide(self, state: Observation, goods_config: GoodsConfig) -> Decision:
        lots = {lot.good: lot for lot in state.auction_lots}
        recipes = goods_config.recipes
        usage = {m: sum(r.inputs.get(m, 0) for r in recipes.values()) for m in goods_config.raw_materials}
        candidates = [m for m in lots if usage.get(m, 0) > 0 and lots[m].quantity > 0]
        scarce = min(candidates, key=lambda m: lots[m].quantity / usage[m]) if candidates else None

        unit = {m: lots[m].reserve_price for m in lots}
        cost = {
            name: sum(unit.get(m, 0.0) * q for m, q in r.inputs.items()) for name, r in recipes.items()
        }

        bids = []
        for material, lot in lots.items():
            if material == scarce:
                bids.append(Bid(material, int(lot.quantity), float(lot.reserve_price * self.markup)))
                continue
            want = sum(r.inputs.get(material, 0) * self.target_units for r in recipes.values())
            want -= state.inventory.get(material, 0)
            if want > 0:
                bids.append(Bid(material, int(want), float(lot.reserve_price * 1.2 + 0.01)))

        assembly = [
            AssemblyOrder(name, self.target_units)
            for name in sorted(recipes, key=lambda n: cost[n], reverse=True)
        ]
        listings = []
        for name, recipe in recipes.items():
            good = recipe.output_good
            quantity = state.inventory.get(good, 0) + self.target_units
            price = max(cost[name], 1.0) * self.price_mult
            listings.append(Listing(good, int(quantity), float(price)))
        # One listing per good (keep the first recipe's price).
        seen: set[str] = set()
        unique = []
        for listing in listings:
            if listing.good not in seen:
                seen.add(listing.good)
                unique.append(listing)
        return Decision(bids=bids, assembly=assembly, listings=unique)
