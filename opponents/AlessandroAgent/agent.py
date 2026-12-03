"""OLA-Pricing agent v2 - Dynamic Market Exchange hackathon.

- Sale prices: Sliding-Window UCB per good on multipliers of a WTP-based anchor,
  with anchor re-centering (non-stationary, OLA Req. 5)
- Pacing: price reduction when stock exceeds expected remaining demand (primal-dual idea)
- Bids: adaptive multiplier on reserve price, capped by product value
- Production: feasible-only, priority by margin per raw unit
"""
from __future__ import annotations

import math
from collections import defaultdict, deque

from dme_simulator.agents import (
    AssemblyOrder,
    BaseAgent,
    Bid,
    Decision,
    Listing,
    Observation,
)
from dme_simulator.config import GoodsConfig

# ---------------------------------------------------------------- parameters
HORIZON = 40  # config/default.yaml -> turns
# Revenue-optimal prices derived from the WTP ranges in default.yaml
PRICE_ANCHOR = {"PHONE": 230.0, "LAPTOP": 760.0, "TABLET": 250.0,
                "SMARTWATCH": 100.0, "CONSOLE": 470.0}
# Expected market demand per turn (25 customers x segment share x preference)
MARKET_DEMAND = {"PHONE": 8.3, "LAPTOP": 3.8, "TABLET": 4.4,
                 "SMARTWATCH": 5.6, "CONSOLE": 2.9}
DEFAULT_ANCHOR_MARKUP = 4.0   # unknown goods: anchor = cost x markup
DEFAULT_DEMAND = 3.0

PRICE_ARMS = [0.65, 0.78, 0.90, 1.00, 1.12]
ARM_ORDER = [3, 2, 4, 1, 0]   # exploration order of untried arms
WINDOW = 12
UCB_C = 0.5
RECENTER_MIN_PULLS = 3

LIQUIDATION_TURNS = 3
FINAL_PRICE_FACTOR = 0.5
MIN_MARGIN = 1.2              # min price / unit cost before liquidation
STOCK_COVER = 2.0             # target stock = cover x expected own sales
SOLDOUT_BOOST = 1.3           # censored demand correction when sold out
INIT_DEMAND_BOOST = 1.5

BID_START = 1.3
BID_UP = 1.25
BID_DOWN = 0.95
BID_VALUE_SHARE = 0.45        # max share of product price paid for its inputs
MAX_SPEND_FRACTION = 0.6
CAPITAL_BUFFER = 300.0
EMA = 0.35
DEBUG = True

def _ema(old, new, a=EMA):
    return new if old is None else (1 - a) * old + a * new

def _clip01(x):
    return 0.0 if x < 0 else 1.0 if x > 1 else x

# ------------------------------------------------------------------ learner
class SlidingWindowUCB:
    def __init__(self, n_arms: int, window: int = WINDOW, c: float = UCB_C):
        self.n, self.c = n_arms, c
        self.hist: deque[tuple[int, float]] = deque(maxlen=window)

    def _stats(self):
        cnt, rew = [0] * self.n, [0.0] * self.n
        for a, r in self.hist:
            cnt[a] += 1
            rew[a] += r
        return cnt, rew

    def select(self) -> int:
        cnt, rew = self._stats()
        for a in ARM_ORDER:
            if a < self.n and cnt[a] == 0:
                return a
        t = max(len(self.hist), 2)
        return max(range(self.n),
                   key=lambda a: rew[a] / cnt[a] + self.c * math.sqrt(2 * math.log(t) / cnt[a]))

    def update(self, arm: int, reward: float):
        self.hist.append((arm, _clip01(reward)))

    def edge_best(self) -> int | None:
        """Return the edge arm if it is the empirical best with enough pulls."""
        cnt, rew = self._stats()
        valid = [a for a in range(self.n) if cnt[a] >= RECENTER_MIN_PULLS]
        if len(valid) < 2:
            return None
        best = max(valid, key=lambda a: rew[a] / cnt[a])
        return best if best in (0, self.n - 1) else None

    def reset(self):
        self.hist.clear()

# -------------------------------------------------------------------- agent
class OlaPricingAgent(BaseAgent):
    def __init__(self) -> None:
        self.t0: int | None = None
        self.anchor: dict[str, float] = {}
        self.bandit: dict[str, SlidingWindowUCB] = {}
        self.demand: dict[str, float] = {}
        self.bid_mult: dict[str, float] = {}
        self.raw_cost: dict[str, float] = {}
        self.reserve: dict[str, float] = {}
        self.prev_inv: dict[str, int] = {}
        self.last_assembled: dict[str, int] = {}
        self.last_used: dict[str, int] = {}
        self.last_bids: dict[str, tuple[int, float]] = {}
        self.last_list: dict[str, tuple] = {}

    def decide(self, state: Observation, goods_config: GoodsConfig) -> Decision:
        try:
            return self._decide(state, goods_config)
        except Exception:
            if DEBUG:
                raise
            self.prev_inv = dict(state.inventory)
            self.last_assembled, self.last_used = {}, {}
            self.last_bids, self.last_list = {}, {}
            return Decision()

    # ------------------------------------------------------------- learning
    def _learn(self, inv: dict[str, int]) -> None:
        for g, (arm, price, offered, ucost, pmax) in self.last_list.items():
            sold = self.prev_inv.get(g, 0) + self.last_assembled.get(g, 0) - inv.get(g, 0)
            sold = max(0, min(offered, sold))
            obs = sold * SOLDOUT_BOOST + 0.5 if sold >= offered else float(sold)
            self.demand[g] = _ema(self.demand.get(g), obs)
            if arm is None:
                continue
            reward = (price - ucost) * sold / max(pmax * offered, 1e-9)
            b = self.bandit[g]
            b.update(arm, reward)
            edge = b.edge_best()
            if edge is not None:
                self.anchor[g] *= PRICE_ARMS[edge]
                b.reset()

        for r, (qty, price) in self.last_bids.items():
            won = inv.get(r, 0) - self.prev_inv.get(r, 0) + self.last_used.get(r, 0)
            won = max(0, min(qty, won))
            fill = won / qty if qty else 1.0
            m = self.bid_mult.get(r, BID_START)
            if fill < 0.5:
                m *= BID_UP
            elif fill >= 0.99:
                m *= BID_DOWN
            self.bid_mult[r] = max(1.0, m)
            if won > 0:
                self.raw_cost[r] = _ema(self.raw_cost.get(r), price)

    # --------------------------------------------------------------- policy
    def _decide(self, state: Observation, gc: GoodsConfig) -> Decision:
        if self.t0 is None:
            self.t0 = state.turn
        turns_left = max(1, HORIZON - (state.turn - self.t0))
        liquidation = turns_left <= LIQUIDATION_TURNS
        n_teams = max(1, len(state.public_capital))
        inv = dict(state.inventory)

        self._learn(inv)

        lots = {lot.good: lot for lot in state.auction_lots}
        for lot in state.auction_lots:
            self.reserve[lot.good] = lot.reserve_price

        def rc(r):  # estimated unit cost of a raw material
            return self.raw_cost.get(r) or self.reserve.get(r) or 1.0

        recipes = gc.recipes
        rec_cost = {n: sum(k * rc(r) for r, k in rec.inputs.items()) for n, rec in recipes.items()}
        unit_cost: dict[str, float] = {}
        for n, rec in recipes.items():
            g = rec.output_good
            unit_cost[g] = min(unit_cost.get(g, math.inf), rec_cost[n])

        for g in gc.finished_goods:
            if g not in unit_cost:
                continue
            self.anchor.setdefault(g, PRICE_ANCHOR.get(g, unit_cost[g] * DEFAULT_ANCHOR_MARKUP))
            self.bandit.setdefault(g, SlidingWindowUCB(len(PRICE_ARMS)))
            self.demand.setdefault(
                g, max(1.0, MARKET_DEMAND.get(g, DEFAULT_DEMAND) / n_teams * INIT_DEMAND_BOOST))

        # recipe priority: margin per unit of raw material
        def score(n):
            rec = recipes[n]
            return (self.anchor[rec.output_good] - rec_cost[n]) / max(1, sum(rec.inputs.values()))

        order = [n for n in sorted(recipes, key=score, reverse=True)
                 if self.anchor.get(recipes[n].output_good, 0) >= MIN_MARGIN * rec_cost[n]]

        target = {g: min(max(1, math.ceil(STOCK_COVER * d)), max(1, math.ceil(d * turns_left)))
                  for g, d in self.demand.items()}

        # ---------------- production (feasible from current inventory only)
        raw_left = {r: inv.get(r, 0) for r in gc.raw_materials}
        produced: dict[str, int] = defaultdict(int)
        plan: dict[str, int] = defaultdict(int)

        def build(n, want):
            ins = recipes[n].inputs
            q = min([want] + [raw_left.get(r, 0) // k for r, k in ins.items()])
            if q > 0:
                plan[n] += q
                produced[recipes[n].output_good] += q
                for r, k in ins.items():
                    raw_left[r] -= q * k

        for n in order:
            g = recipes[n].output_good
            build(n, target.get(g, 1) - inv.get(g, 0) - produced[g])
        if liquidation:  # raw materials are worthless at the end: convert them
            for n in order:
                build(n, 10**6)

        # ---------------- bids
        bids: list[Bid] = []
        self.last_bids = {}
        if turns_left >= 2:
            need: dict[str, int] = defaultdict(int)
            covered: set[str] = set()
            for n in order:
                g = recipes[n].output_good
                if g in covered:
                    continue
                covered.add(g)
                d = self.demand.get(g, 1.0)
                buy_target = min(target.get(g, 1), math.ceil(d * (turns_left - 1)))
                short = buy_target - inv.get(g, 0) - produced[g]
                if short > 0:
                    for r, k in recipes[n].inputs.items():
                        need[r] += short * k

            cap: dict[str, float] = {}
            for n in order:
                rec = recipes[n]
                ref = sum(k * self.reserve.get(r, rc(r)) for r, k in rec.inputs.items())
                for r in rec.inputs:
                    share = self.reserve.get(r, rc(r)) / max(ref, 1e-9)
                    cap[r] = max(cap.get(r, 0.0), BID_VALUE_SHARE * self.anchor[rec.output_good] * share)

            draft = []
            for r, q in need.items():
                lot = lots.get(r)
                q = min(q - raw_left.get(r, 0), lot.quantity if lot else 0)
                if q <= 0 or cap.get(r, 0.0) < lot.reserve_price:
                    continue
                m = self.bid_mult.setdefault(r, BID_START)
                price = max(lot.reserve_price, min(lot.reserve_price * m, cap[r]))
                draft.append((r, q, round(price, 2)))

            budget = max(0.0, min(state.capital * MAX_SPEND_FRACTION, state.capital - CAPITAL_BUFFER))
            total = sum(q * p for _, q, p in draft)
            scale = 1.0 if total <= budget else budget / total
            for r, q, p in draft:
                q = int(q * scale)
                if q > 0:
                    bids.append(Bid(r, q, float(p)))
                    self.last_bids[r] = (q, p)

        # ---------------- listings
        listings: list[Listing] = []
        self.last_list = {}
        for g in gc.finished_goods:
            avail = inv.get(g, 0) + produced.get(g, 0)
            if avail <= 0 or g not in self.anchor:
                continue
            a, uc = self.anchor[g], unit_cost.get(g, 0.0)
            if liquidation:
                frac = FINAL_PRICE_FACTOR + (1 - FINAL_PRICE_FACTOR) * (turns_left - 1) / LIQUIDATION_TURNS
                arm, price = None, max(1.0, a * frac)
            else:
                arm = self.bandit[g].select()
                price = a * PRICE_ARMS[arm]
                overstock = avail / max(self.demand.get(g, 1.0) * turns_left, 1e-9)
                if overstock > 1:  # pacing: sell faster when stock exceeds remaining demand
                    price *= max(0.7, overstock ** -0.25)
                price = max(price, MIN_MARGIN * uc)
            price = round(price, 2)
            listings.append(Listing(g, int(avail), float(price)))
            self.last_list[g] = (arm, price, int(avail), uc, a * PRICE_ARMS[-1])

        self.last_assembled = dict(produced)
        used: dict[str, int] = defaultdict(int)
        for n, q in plan.items():
            for r, k in recipes[n].inputs.items():
                used[r] += q * k
        self.last_used = dict(used)
        self.prev_inv = inv

        assembly = [AssemblyOrder(n, int(plan[n])) for n in order if plan.get(n, 0) > 0]
        return Decision(bids=bids, assembly=assembly, listings=listings)