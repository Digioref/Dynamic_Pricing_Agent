"""Aggressive bidder from tools/diag.py (F6 crowd test), as a loadable bundle.

Bids 4x reserve on a third of every lot; builds and prices like DummyAgent x1.5.
Sparring only (not a submission).
"""

from dme_simulator.agents import BaseAgent, Bid, Decision, Listing
from dme_simulator.agents.builtin_bundles.DummyAgent.agent import DummyAgent


class AggroAgent(BaseAgent):
    def __init__(self):
        self.inner = DummyAgent()

    def decide(self, state, goods_config):
        d = self.inner.decide(state, goods_config)
        bids = [Bid(l.good, l.quantity // 3, l.reserve_price * 4) for l in state.auction_lots]
        listings = [Listing(x.good, x.quantity, x.price * 1.5) for x in d.listings]
        return Decision(bids=bids, assembly=d.assembly, listings=listings)
