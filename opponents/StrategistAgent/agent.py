"""StrategistAgent: Bayesian pricing + newsvendor stocking + shaded bidding.

Turn pipeline
1. Reconstruct last turn's outcome from the cumulative transaction lists:
   units sold per good at my price (censored if I sold out), units won per
   material, and whether a production cap was binding.
2. Price every finished good with its `DemandModel` (Thompson / greedy).
3. Stock target per good = Poisson quantile of forecast demand, at the
   newsvendor ratio  margin / (margin + holding * cost).
4. Build orders in priority order (profit per unit, penalised by contested
   materials) and bid for the missing materials with `MaterialBidder` quotes,
   capped by each material's shadow value.
5. List everything held or being built at the chosen price.

Only public inputs and the agent's own memory are used.  Any internal error
falls back to a safe decision (list current stock, no bids).
"""

from __future__ import annotations

import math
import time
import traceback

from dme_simulator.agents import (
    AssemblyOrder,
    BaseAgent,
    Bid,
    Decision,
    Listing,
    Observation,
)
from dme_simulator.config import GoodsConfig

from .bidding import MaterialBidder
from .demand import DemandModel, ExpoDemandModel, poisson_quantile

DEFAULT_PARAMS: dict = {
    # --- demand model (demand.py): "expo" (log-linear GLM) or "weibull"
    "demand_model": "expo",
    "expo_markup": 1.5,
    "expo_alpha_sd": 2.0,
    "expo_theta_sd": 1.0,
    "s_min": 0.6,
    "s_max": 400.0,
    "n_scales": 36,
    "shapes": (1.5, 2.5, 4.0, 7.0, 12.0),
    "prior_center": 8.0,
    "prior_sd": 1.2,
    "volume_prior": 3.0,
    "volume_strength": 0.5,
    "discount": 0.8,  # T17/F22 (was 0.88)
    "max_obs": 60,
    "n_prices": 90,
    "p_min": 1.02,
    "p_max": 450.0,
    "temp": 1.0,
    "censor_bonus": 1.0,
    "censor_frac": 0.5,
    "min_explore": 0.15,
    "explore_halflife": 4.0,
    "regrid_mass": 0.5,
    "regrid_factor": 8.0,
    "trust_window": 12,
    "up_factor": 1.15,
    "sellout_up_factor": 1.35,
    "cold_mult": 4.0,
    "dry_factor": 0.8,
    "jitter_prob": 0.3,
    "jitter_size": 0.12,
    "jitter_down_prob": 0.5,
    # --- pricing / stocking
    "min_markup": 1.05,
    "holding": 0.5,
    "ratio_min": 0.5,
    "ratio_max": 0.9,
    "demand_inflation": 0.25,
    "min_stock": 1,
    "probe_stock": 2,
    "proven_stock": 2,
    "sellout_stock_mult": 2.0,
    # --- bidding (bidding.py)
    "up_step": 0.12,
    "down_mult": 0.85,
    "down_abs": 0.01,
    "jump_mult": 1.6,
    "jump_abs": 0.3,
    "fail_memory": 6,
    "fail_margin": 0.05,
    "mu_max": 20.0,
    "tick_abs": 0.01,
    "tick_rel": 0.002,
    "shadow_kappa": 0.2,
    "budget_frac": 0.7,  # T17/F22 (was 0.9)
    "deny_frac": 0.0,  # T22: no denial bids at any field size (was 0.9 in T17/F22)
    "deny_budget": 0.05,  # T17/F22 (was 0.15)
    "deny_min_short": 0.3,
    # --- robustness
    "slow_call_s": 0.07,
    # --- field size (T18/F23): with >= crowd_n teams in the market (counted
    # from public_capital on the first turn), crowd_params override the
    # values above, except ones passed explicitly to the constructor.
    "crowd_n": 12,
    # T20/F23 "cash combo": no denial bids, small budget and stock, higher floor.
    # portal50 rank 25.8 -> 5.1 /50; mid20 6.1 -> 2.8; hard unchanged (< crowd_n).
    "crowd_params": {
        "deny_frac": 0.0,
        "budget_frac": 0.2,
        "probe_stock": 1,
        "proven_stock": 1,
        "holding": 2.0,
        "min_markup": 1.5,
        "glut_max": 6.0,  # T22: skip goods rivals already flood (portal50 7.75 -> 5.0)
    },
    # Stop bidding while capital < (1 - cash_guard) x first-turn capital
    # (0 = off).  In big fields most teams lose money (F23).
    "cash_guard": 0.0,
    # T22: don't build a good when rivals already hold > glut_max turns of its
    # observed market sales (from public_inventories).  inf = off.
    "glut_max": math.inf,
    "glut_alpha": 0.4,  # EMA weight for rivals' per-turn shelf outflow
    # T24 market mood (>= crowd_n teams only): median rival capital vs its
    # first-turn value.  Below -mkt_stop: no bids (market loses money).
    # Above +mkt_boost_at: budget_frac -> mkt_boost_budget, glut_max x2.
    "mkt_min_turn": 4,
    "mkt_stop": math.inf,
    "mkt_boost_at": math.inf,
    "mkt_boost_budget": 0.5,
}


class StrategistAgent(BaseAgent):
    def __init__(self, **overrides) -> None:
        unknown = set(overrides) - set(DEFAULT_PARAMS)
        if unknown:
            raise TypeError(f"unknown StrategistAgent params: {sorted(unknown)}")
        self.params = {**DEFAULT_PARAMS, **overrides}
        self._explicit = set(overrides)
        self.n_teams = 0
        self.error_count = 0
        self.last_error = ""
        self._ready = False

        self.me: str | None = None
        self.n_sales_seen = 0
        self.n_auction_seen = 0

        self.models: dict[str, DemandModel] = {}
        self.bidders: dict[str, MaterialBidder] = {}
        self.material_ref: dict[str, float] = {}  # last reserve / paid price
        self.cap_prev: dict[str, float] = {}  # last shadow-value bid cap per material
        self.prices: dict[str, float] = {}  # last chosen sale price per good
        self.cap_estimate: int | None = None

        self.prev_turn: int | None = None
        self.prev_capital: float | None = None
        self.prev_inventory: dict[str, int] = {}
        self.prev_listings: dict[str, tuple[float, int]] = {}
        self.prev_orders: list[tuple[str, int]] = []
        self.prev_elapsed = 0.0
        self.prev_maybe_dropped = False
        self.prev_public: dict[str, dict[str, int]] = {}
        self.rival_flow: dict[str, float] = {}  # EMA of rivals' units leaving shelves per good
        self.glut: dict[str, float] = {}
        self.cap0: dict[str, float] = {}  # rivals' first-turn capital
        self.mood = "normal"  # "stop" | "normal" | "boost"

    # ================================================================ API
    def decide(self, state: Observation, goods_config: GoodsConfig) -> Decision:
        started = time.perf_counter()
        # A slow previous call may have been replaced by an empty decision.
        self.prev_maybe_dropped = self.prev_elapsed > float(self.params["slow_call_s"])
        try:
            return self._decide(state, goods_config)
        except Exception:
            self.error_count += 1
            self.last_error = traceback.format_exc()
            try:
                return self._fallback(state, goods_config)
            except Exception:
                self.last_error += "\n[fallback]\n" + traceback.format_exc()
                self.prev_listings = {}
                self.prev_orders = []
                return Decision()
        finally:
            self.prev_elapsed = time.perf_counter() - started

    # ============================================================== setup
    def _apply_field_size(self, state: Observation) -> None:
        """Big markets (many teams) get crowd_params; must run before _setup."""
        self.n_teams = len(state.public_capital or {})
        self.start_capital = float(state.capital)
        crowd = self.params.get("crowd_params") or {}
        if self.n_teams >= int(self.params["crowd_n"]) and crowd:
            for key, value in crowd.items():
                if key in DEFAULT_PARAMS and key not in self._explicit and key not in ("crowd_n", "crowd_params"):
                    self.params[key] = value

    def _setup(self, goods_config: GoodsConfig) -> None:
        self.raw = list(goods_config.raw_materials)
        self.finished = list(goods_config.finished_goods)
        self.recipes_for: dict[str, list[tuple[str, dict[str, int]]]] = {
            good: [] for good in self.finished
        }
        for name, recipe in goods_config.recipes.items():
            inputs = {m: int(q) for m, q in recipe.inputs.items() if int(q) > 0}
            if recipe.output_good in self.recipes_for and inputs:
                self.recipes_for[recipe.output_good].append((name, inputs))
        for material in self.raw:
            self.bidders[material] = MaterialBidder(self.params)
        self._ready = True

    # ========================================================== main turn
    def _decide(self, state: Observation, goods_config: GoodsConfig) -> Decision:
        if not self._ready:
            self._apply_field_size(state)
            self._setup(goods_config)
        p = self.params
        turn = int(state.turn)
        inventory = {g: int(q) for g, q in state.inventory.items()}
        lots = {lot.good: lot for lot in state.auction_lots}
        for good, lot in lots.items():
            if lot.reserve_price > 0:
                self.material_ref[good] = float(lot.reserve_price)

        self._identify(state)
        self._market(state)
        self._ingest(state, inventory)

        # ---- unit-cost estimates: what we expect to pay (bid, capped by last
        # turn's shadow-value cap) and the market floor (reserve price).
        unit_price: dict[str, float] = {}
        unit_floor: dict[str, float] = {}
        for material in self.raw:
            lot = lots.get(material)
            if lot is not None:
                quote = self.bidders[material].quote(float(lot.reserve_price))
                unit_price[material] = min(quote, self.cap_prev.get(material, math.inf))
                unit_floor[material] = float(lot.reserve_price)
            else:
                unit_price[material] = self.material_ref.get(material, 0.0)
                unit_floor[material] = self.material_ref.get(material, 0.0)

        recipe_of: dict[str, tuple[str, dict[str, int]]] = {}
        cost: dict[str, float] = {}
        floor_cost: dict[str, float] = {}
        for good in self.finished:
            options = self.recipes_for.get(good, [])
            if options:
                name, inputs = min(
                    options,
                    key=lambda item: sum(unit_price.get(m, 0.0) * q for m, q in item[1].items()),
                )
                recipe_of[good] = (name, inputs)
                cost[good] = sum(unit_price.get(m, 0.0) * q for m, q in inputs.items())
                floor_cost[good] = sum(unit_floor.get(m, 0.0) * q for m, q in inputs.items())
            else:
                cost[good] = 0.0
                floor_cost[good] = 0.0

        # ---- pricing and demand forecasts
        positive = [c for c in cost.values() if c > 0]
        fallback_scale = sorted(positive)[len(positive) // 2] if positive else 10.0
        price: dict[str, float] = {}
        demand: dict[str, float] = {}
        for good in self.finished:
            if good not in recipe_of and inventory.get(good, 0) <= 0:
                continue
            model = self._model(good, cost[good] if cost[good] > 0 else fallback_scale, turn)
            floor = floor_cost[good] * float(p["min_markup"]) + 0.01
            chosen = model.choose_price(cost[good], floor, turn)
            price[good] = chosen
            demand[good] = model.demand_mean(chosen)

        # ---- stock targets (newsvendor) and build quantities
        build: dict[str, int] = {}
        for good, chosen in price.items():
            if good not in recipe_of:
                continue
            margin = max(chosen - cost[good], 0.0)
            denom = margin + float(p["holding"]) * max(cost[good], 1e-9)
            ratio = margin / denom if denom > 0 else float(p["ratio_min"])
            ratio = min(max(ratio, float(p["ratio_min"])), float(p["ratio_max"]))
            model = self.models[good]
            inflation = 1.0 + float(p["demand_inflation"]) / math.sqrt(1.0 + model.n_eff)
            target = poisson_quantile(demand[good] * inflation, ratio)
            if not model.has_recent_sale(turn):
                # Unproven good: hold a small probe stock, not a forecast.
                target = min(target, int(p["probe_stock"]))
            else:
                target = max(target, int(p["proven_stock"]))
            sellout = model.last_sellout(turn)
            if sellout > 0:
                # Stock limited last turn: grow it so demand is observed uncensored.
                target = max(target, int(math.ceil(sellout * float(p["sellout_stock_mult"]))) + 1)
            glut_cap = float(p["glut_max"]) * (2.0 if self.mood == "boost" else 1.0)
            if self.glut.get(good, 0.0) > glut_cap:
                # Rivals already hold many turns of this good's market sales.
                target = 0
            target = max(target, int(p["min_stock"]))
            build[good] = max(0, target - inventory.get(good, 0))

        # ---- priority: profit per unit, penalised by contested materials
        def priority(good: str) -> float:
            _, inputs = recipe_of[good]
            pressure = sum(q * self.bidders[m].short for m, q in inputs.items() if m in self.bidders)
            return (price[good] - cost[good]) / (1.0 + pressure)

        order = sorted(build, key=priority, reverse=True)

        # ---- material needs (respecting an inferred production cap, +1 probe)
        remaining_cap = math.inf if self.cap_estimate is None else self.cap_estimate + 1
        need: dict[str, int] = {m: 0 for m in self.raw}
        for good in order:
            quantity = int(min(build[good], remaining_cap))
            remaining_cap -= quantity
            for material, q in recipe_of[good][1].items():
                need[material] = need.get(material, 0) + q * quantity

        # ---- shadow value of each material (best margin it enables per unit)
        shadow: dict[str, float] = {}
        for good in order:
            margin = max(price[good] - cost[good], 0.0)
            for material, q in recipe_of[good][1].items():
                shadow[material] = max(shadow.get(material, 0.0), margin / q)

        # ---- bids
        bids_plan: list[tuple[str, int, float]] = []
        capital = max(float(state.capital), 0.0)
        for material, lot in lots.items():
            bidder = self.bidders.get(material)
            if bidder is None or lot.quantity <= 0:
                continue
            reserve = float(lot.reserve_price)
            quantity = max(0, need.get(material, 0) - inventory.get(material, 0))
            cap_price = reserve + float(p["shadow_kappa"]) * shadow.get(material, 0.0)
            if shadow.get(material, 0.0) > 0.0 and reserve > 0.0:
                # Never let the learned markup run past what the margin justifies
                # (it would also inflate our own cost estimates and prices).
                tick = float(p["tick_abs"]) + float(p["tick_rel"]) * reserve
                bidder.mu = min(bidder.mu, max(0.0, (cap_price - tick) / reserve - 1.0))
                self.cap_prev[material] = cap_price
            bid_price = max(min(bidder.quote(reserve), cap_price), reserve)
            if (
                float(p["deny_frac"]) > 0.0
                and bidder.short >= float(p["deny_min_short"])
                and shadow.get(material, 0.0) > 3.0 * bid_price
                and bid_price > 0
            ):
                extra = int(float(p["deny_frac"]) * lot.quantity)
                affordable = int(float(p["deny_budget"]) * capital / bid_price)
                quantity = max(quantity, min(extra, affordable))
            quantity = min(quantity, int(lot.quantity))
            if quantity > 0:
                bids_plan.append((material, quantity, bid_price))

        guard = float(p.get("cash_guard", 0.0))
        start = getattr(self, "start_capital", 0.0)
        if guard > 0.0 and start > 0.0 and capital < (1.0 - guard) * start:
            bids_plan = []  # losing money: stop buying, keep selling what we hold
        if self.mood == "stop":
            bids_plan = []  # the market as a whole is losing money: sit out
        planned = sum(q * b for _, q, b in bids_plan)
        budget_frac = float(p["mkt_boost_budget"]) if self.mood == "boost" else float(p["budget_frac"])
        budget = budget_frac * capital
        if planned > budget and planned > 0:
            scale = budget / planned
            bids_plan = [(m, int(q * scale), b) for m, q, b in bids_plan]

        bids: list[Bid] = []
        for bidder in self.bidders.values():
            bidder.last_qty = 0
        for material, quantity, bid_price in bids_plan:
            if quantity <= 0 or not math.isfinite(bid_price):
                continue
            bids.append(Bid(material, int(quantity), float(bid_price)))
            self.bidders[material].last_qty = int(quantity)
            self.bidders[material].last_price = float(bid_price)
            self.bidders[material].last_reserve = float(lots[material].reserve_price)

        # ---- assembly and listings
        assembly = [
            AssemblyOrder(recipe_of[good][0], int(build[good]))
            for good in order
            if build[good] > 0
        ]
        listings: list[Listing] = []
        listed: dict[str, tuple[float, int]] = {}
        for good in self.finished:
            if good not in price:
                continue
            quantity = inventory.get(good, 0) + build.get(good, 0)
            if quantity <= 0:
                continue
            listings.append(Listing(good, int(quantity), float(price[good])))
            listed[good] = (float(price[good]), int(quantity))

        self.prices.update(price)
        self._remember(state, inventory, listed, [(a.recipe_name, a.quantity) for a in assembly])
        return Decision(bids=bids, assembly=assembly, listings=listings)

    # ===================================================== demand models
    def _model(self, good: str, scale: float, turn: int) -> DemandModel:
        model = self.models.get(good)
        if model is None:
            cls = ExpoDemandModel if self.params["demand_model"] == "expo" else DemandModel
            model = cls(max(scale, 1e-6), self.params)
            self.models[good] = model
        model.update_posterior(turn)
        # Valuations far above the grid: widen it, keeping the observations.
        if model.n_eff >= 2.0 and model.top_scale_mass() > float(self.params["regrid_mass"]):
            model = model.rescaled(float(self.params["regrid_factor"]))
            self.models[good] = model
            model.update_posterior(turn)
        return model

    # ======================================================== feedback
    def _identify(self, state: Observation) -> None:
        candidates = [
            team
            for team, capital in state.public_capital.items()
            if capital == state.capital
            and state.public_inventories.get(team) == state.inventory
        ]
        if len(candidates) == 1:
            self.me = candidates[0]
        elif self.me is None and candidates and len(state.public_capital) == 1:
            self.me = candidates[0]

    def _market(self, state: Observation) -> None:
        """Rivals' finished-goods supply vs how fast it leaves their shelves (T22)."""
        public = state.public_inventories or {}
        alpha = float(self.params["glut_alpha"])
        for good in self.finished:
            stock = 0
            outflow = 0
            for team, inv in public.items():
                if team == self.me:
                    continue
                now = int(inv.get(good, 0))
                stock += now
                before = self.prev_public.get(team, {}).get(good)
                if before is not None and before > now:
                    outflow += before - now
            if self.prev_public:
                flow = self.rival_flow.get(good)
                self.rival_flow[good] = outflow if flow is None else (1 - alpha) * flow + alpha * outflow
            self.glut[good] = stock / max(self.rival_flow.get(good, 0.0), 1.0) if self.prev_public else 0.0
        self.prev_public = {team: dict(inv) for team, inv in public.items()}

        # Market mood from rivals' capital (T24).
        capital = state.public_capital or {}
        if not self.cap0:
            self.cap0 = {t: float(c) for t, c in capital.items()}
        growth = sorted(
            float(c) / self.cap0[t] - 1.0
            for t, c in capital.items()
            if t != self.me and self.cap0.get(t, 0.0) > 0.0
        )
        p = self.params
        self.mood = "normal"
        if growth and self.n_teams >= int(p["crowd_n"]) and int(state.turn) >= int(p["mkt_min_turn"]):
            median = growth[len(growth) // 2]
            if median < -float(p["mkt_stop"]):
                self.mood = "stop"
            elif median > float(p["mkt_boost_at"]):
                self.mood = "boost"

    def _mine(self, team: str, all_parties: set[str]) -> bool:
        if self.me is not None:
            return team == self.me
        # Unknown identity: safe only if everything visible is ours.
        return len(all_parties) <= 1

    def _ingest(self, state: Observation, inventory: dict[str, int]) -> None:
        sales = state.sales_transactions
        auctions = state.auction_transactions
        new_sales = sales[self.n_sales_seen:]
        new_auctions = auctions[self.n_auction_seen:]
        self.n_sales_seen = len(sales)
        self.n_auction_seen = len(auctions)
        if self.prev_turn is None:
            return

        sellers = {s.seller for s in new_sales}
        buyers = {a.buyer for a in new_auctions}
        sold: dict[str, int] = {}
        for sale in new_sales:
            if self._mine(sale.seller, sellers):
                sold[sale.good] = sold.get(sale.good, 0) + int(sale.quantity)
        won: dict[str, int] = {}
        rival_best: dict[str, float] = {}
        for result in new_auctions:
            if self._mine(result.buyer, buyers):
                won[result.good] = won.get(result.good, 0) + int(result.quantity)
                if result.price > 0:
                    self.material_ref[result.good] = float(result.price)
            elif self.me is not None:
                rival_best[result.good] = max(rival_best.get(result.good, 0.0), float(result.price))

        # A decision that ran too long may have been replaced by an empty one;
        # its outcome says nothing about prices or bids, so skip learning.
        if self.prev_maybe_dropped and not sold and not won:
            for bidder in self.bidders.values():
                bidder.last_qty = 0
            return

        for material, bidder in self.bidders.items():
            bidder.update(int(state.turn), won.get(material, 0), rival_best.get(material))

        # Demand observations (one listing per good -> all sales at that price).
        for good, (listed_price, listed_qty) in self.prev_listings.items():
            units = sold.get(good, 0)
            offered = min(listed_qty, inventory.get(good, 0) + units)
            if offered <= 0:
                continue
            model = self.models.get(good)
            if model is not None:
                model.add(self.prev_turn, listed_price, units, censored=units >= offered)

        # Production-cap inference: compare built units with what materials allowed.
        if self.prev_orders:
            stock = dict(self.prev_inventory)
            for material, units in won.items():
                stock[material] = stock.get(material, 0) + units
            expected = 0
            for recipe_name, quantity in self.prev_orders:
                inputs = self._inputs_of(recipe_name)
                if not inputs:
                    continue
                possible = min(stock.get(m, 0) // q for m, q in inputs.items())
                made = max(0, min(quantity, possible))
                for m, q in inputs.items():
                    stock[m] = stock.get(m, 0) - q * made
                expected += made
            actual = 0
            for good in self.finished:
                delta = inventory.get(good, 0) - self.prev_inventory.get(good, 0) + sold.get(good, 0)
                actual += max(0, delta)
            if actual > 0 and actual < expected:
                self.cap_estimate = actual if self.cap_estimate is None else min(self.cap_estimate, actual)
            if self.cap_estimate is not None and actual > self.cap_estimate:
                self.cap_estimate = actual

    def _inputs_of(self, recipe_name: str) -> dict[str, int]:
        for options in self.recipes_for.values():
            for name, inputs in options:
                if name == recipe_name:
                    return inputs
        return {}

    def _remember(
        self,
        state: Observation,
        inventory: dict[str, int],
        listed: dict[str, tuple[float, int]],
        orders: list[tuple[str, int]],
    ) -> None:
        self.prev_turn = int(state.turn)
        self.prev_capital = float(state.capital)
        self.prev_inventory = dict(inventory)
        self.prev_listings = listed
        self.prev_orders = orders

    # ========================================================= fallback
    def _fallback(self, state: Observation, goods_config: GoodsConfig) -> Decision:
        """No bids, no building: list held goods at the last known prices."""
        inventory = {g: int(q) for g, q in state.inventory.items()}
        listings: list[Listing] = []
        listed: dict[str, tuple[float, int]] = {}
        for good in goods_config.finished_goods:
            quantity = inventory.get(good, 0)
            chosen = self.prices.get(good)
            if quantity > 0 and chosen is not None and math.isfinite(chosen) and chosen > 0:
                listings.append(Listing(good, int(quantity), float(chosen)))
                listed[good] = (float(chosen), int(quantity))
        for bidder in self.bidders.values():
            bidder.last_qty = 0
        self._remember(state, inventory, listed, [])
        return Decision(bids=[], assembly=[], listings=listings)
