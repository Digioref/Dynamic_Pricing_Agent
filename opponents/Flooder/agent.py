"""Flooder: sparring agent for tests (T43, Emanuele).  Not a submission.

Holds `stock` units of every good (one offer per unit), prices each at `mult` x its cost at
today's reserve prices (or at fixed `prices`), bids `bid` x reserve and stops buying after turn
`stop`.  With mult 5, stock 200 it reproduces the profile of the team that won the default
board in portal tournament #65 (flat, then a steady climb) and pushes best_res_ema_agent v2
from ~60k down to ~27k: see REVIEW F37.
"""
from dme_simulator.agents import AssemblyOrder, BaseAgent, Bid, Decision, Listing, Observation
from dme_simulator.config import GoodsConfig

class Flooder(BaseAgent):
    def __init__(self, prices=None, stock=60, bid=1.5, start=1, stop=10**9, mult=None, stocks=None):
        self.prices = prices or {}
        self.stock = stock; self.bid = bid; self.start = start; self.stop = stop; self.mult = mult; self.stocks = stocks or {}

    def decide(self, state: Observation, goods_config: GoodsConfig) -> Decision:
        lots = {l.good: l for l in state.auction_lots}
        inv = state.inventory
        need = {m: 0 for m in goods_config.raw_materials}
        assembly = []
        listings = []
        cost = {}
        for name, r in goods_config.recipes.items():
            g = r.output_good
            cost[g] = sum(lots[m].reserve_price * q for m, q in r.inputs.items() if m in lots)
        if self.start <= state.turn <= self.stop:
            for name, r in goods_config.recipes.items():
                g = r.output_good
                tgt = self.stocks.get(g, self.stock)
                want = max(0, tgt - inv.get(g, 0))
                if want > 0:
                    assembly.append(AssemblyOrder(name, want))
                    for m, q in r.inputs.items():
                        need[m] += q * want
        bids = []
        cash = state.capital
        for m, n in need.items():
            n = max(0, n - inv.get(m, 0))
            if n > 0 and m in lots:
                n = min(n, lots[m].quantity)
                p = lots[m].reserve_price * self.bid
                n = min(n, int(0.25 * cash / max(p, 1e-9)))
                if n > 0:
                    bids.append(Bid(m, n, p))
        for g in goods_config.finished_goods:
            q = inv.get(g, 0)
            if q > 0:
                p = self.prices.get(g) if self.mult is None else cost.get(g, 50.0) * self.mult
                if p:
                    listings.extend([Listing(g, 1, float(p))] * min(q, 3000))
        return Decision(bids=bids, assembly=assembly, listings=listings)
