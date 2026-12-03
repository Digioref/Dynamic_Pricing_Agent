"""Sparring opponent: adaptive hill-climbing pricer (a decent 'smart team').

Local testing only.  Per good it raises the price after selling out, holds or
nudges down after partial sales and cuts after no sales, never below
`floor_mult`x material cost.  It keeps `target_units` of each good in stock and
bids slightly above reserve.
"""

from __future__ import annotations

from dme_simulator.agents import AssemblyOrder, BaseAgent, Bid, Decision, Listing, Observation
from dme_simulator.config import GoodsConfig


class UndercutterAgent(BaseAgent):
    def __init__(
        self,
        start_mult: float = 4.0,
        floor_mult: float = 1.3,
        target_units: int = 4,
        bid_markup: float = 1.15,
    ) -> None:
        self.start_mult = start_mult
        self.floor_mult = floor_mult
        self.target_units = target_units
        self.bid_markup = bid_markup
        self.price: dict[str, float] = {}
        self.listed: dict[str, int] = {}
        self.seen = 0

    def decide(self, state: Observation, goods_config: GoodsConfig) -> Decision:
        lots = {lot.good: lot for lot in state.auction_lots}
        unit = {m: lots[m].reserve_price for m in lots}
        recipe_for = {}
        for name, recipe in goods_config.recipes.items():
            recipe_for.setdefault(recipe.output_good, (name, recipe))
        cost = {
            good: sum(unit.get(m, 0.0) * q for m, q in recipe.inputs.items())
            for good, (_, recipe) in recipe_for.items()
        }

        sales = state.sales_transactions[self.seen:]
        self.seen = len(state.sales_transactions)
        sold: dict[str, int] = {}
        for sale in sales:
            sold[sale.good] = sold.get(sale.good, 0) + sale.quantity

        for good in recipe_for:
            floor = max(cost[good], 1.0) * self.floor_mult
            if good not in self.price:
                self.price[good] = max(cost[good], 1.0) * self.start_mult
                continue
            listed = self.listed.get(good, 0)
            units = sold.get(good, 0)
            if listed <= 0:
                continue
            if units >= listed:
                self.price[good] *= 1.12
            elif units > 0:
                self.price[good] *= 0.98
            else:
                self.price[good] *= 0.85
            self.price[good] = max(self.price[good], floor)

        want: dict[str, int] = {}
        for good, (_, recipe) in recipe_for.items():
            missing = max(0, self.target_units - state.inventory.get(good, 0))
            for m, q in recipe.inputs.items():
                want[m] = want.get(m, 0) + q * missing
        bids = []
        for material, lot in lots.items():
            quantity = want.get(material, 0) - state.inventory.get(material, 0)
            if quantity > 0:
                bids.append(Bid(material, int(quantity), float(lot.reserve_price * self.bid_markup + 0.01)))

        assembly = [
            AssemblyOrder(name, max(0, self.target_units - state.inventory.get(good, 0)))
            for good, (name, _) in recipe_for.items()
        ]
        listings = []
        self.listed = {}
        for good in recipe_for:
            quantity = state.inventory.get(good, 0) + self.target_units
            listings.append(Listing(good, int(quantity), float(self.price[good])))
            self.listed[good] = quantity
        return Decision(bids=bids, assembly=assembly, listings=listings)
