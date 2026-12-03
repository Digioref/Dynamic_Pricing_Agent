"""Known-market engine: the official ``default`` scenario played with its published numbers.

``config/default.yaml`` ships with the simulator, so on that scenario nothing has to be learned
about customers: how many arrive each turn, which good each segment wants, what they will pay
and how they choose (weight exp(-beta * price) per offer among the offers they can afford).
The only unknown is the rivals.  They enter every formula through one number per good, W: the
sum of exp(-beta * price) over the rival offers our customers can also afford.  W is estimated
from our own sales (what we sold against what the known demand would have given us alone) and
drives three decisions:

* price: the price that maximises (price - unit value) x expected sales, on a grid;
* stock: every held unit is one offer, so share grows with stock.  The stock that maximises
  remaining-game profit against rival weight R (in units of one of our offers) is
  sqrt(D * R * H * margin / cost) - R, with D customers per turn and H turns left;
* run-down: near the end a unit is worth what it can still earn, H * price * dS/dn, which
  falls to zero.  That value replaces cost in the price, so stock is sold down, not left over.

The scenario is recognised on the first turn from the goods, the recipes and the exact reserve
prices of the first lots (they are a published function of the lot sizes).  Anything else, or
sales that the published demand cannot produce, switches the engine off and the agent plays
its general logic.
"""

from __future__ import annotations

import math

BETA = 0.01
CUSTOMERS_BASE = 25
CUSTOMERS_AMP = 8.0
CUSTOMERS_PERIOD = 5.0
# (share of customers, preference weights, willingness to pay per good)
SEGMENTS = (
    (0.45, {"SMARTWATCH": 3, "PHONE": 2, "TABLET": 1},
     {"SMARTWATCH": (90.0, 180.0), "PHONE": (150.0, 280.0), "TABLET": (180.0, 320.0)}),
    (0.35, {"PHONE": 3, "TABLET": 2, "CONSOLE": 1, "LAPTOP": 1},
     {"PHONE": (250.0, 420.0), "TABLET": (300.0, 520.0), "CONSOLE": (350.0, 600.0), "LAPTOP": (450.0, 750.0)}),
    (0.20, {"LAPTOP": 3, "CONSOLE": 2, "PHONE": 1},
     {"LAPTOP": (800.0, 1400.0), "CONSOLE": (600.0, 1000.0), "PHONE": (400.0, 650.0)}),
)
# production_min, production_max, base_price, price_stock_factor, price_floor_multiplier
SUPPLIERS = {
    "CHIP": (34, 52, 15.0, 0.25, 0.55),
    "DISPLAY": (17, 26, 25.0, 0.30, 0.50),
    "BATTERY": (26, 35, 10.0, 0.20, 0.50),
    "CASING": (23, 32, 6.0, 0.15, 0.45),
}
RECIPES = {
    "PHONE": {"CHIP": 1, "DISPLAY": 1, "BATTERY": 1, "CASING": 1},
    "LAPTOP": {"CHIP": 2, "DISPLAY": 1, "BATTERY": 1, "CASING": 1},
    "TABLET": {"CHIP": 1, "DISPLAY": 1, "BATTERY": 1},
    "SMARTWATCH": {"CHIP": 1, "BATTERY": 1, "CASING": 1},
    "CONSOLE": {"CHIP": 3, "CASING": 2, "BATTERY": 1},
}
DEFAULT_CAPITAL = 12000.0
DEFAULT_TURNS = 120  # portal length of the default scenario (the yaml itself says 40)

_SQRT2 = math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def matches_default(goods_config, lots, turn: int) -> bool:
    """True when goods, recipes and the published lots are those of the official default."""
    try:
        if set(goods_config.finished_goods) != set(RECIPES) or set(goods_config.raw_materials) != set(SUPPLIERS):
            return False
        seen = set()
        for recipe in goods_config.recipes.values():
            want = RECIPES.get(recipe.output_good)
            got = {m: int(q) for m, q in recipe.inputs.items() if int(q) > 0}
            if want is None or got != want:
                return False
            seen.add(recipe.output_good)
        if seen != set(RECIPES):
            return False
        by_good = {lot.good: lot for lot in lots}
        if set(by_good) != set(SUPPLIERS):
            return False
        for material, (lo, hi, base, factor, floor) in SUPPLIERS.items():
            lot = by_good[material]
            quantity = int(lot.quantity)
            reserve = float(lot.reserve_price)
            if turn <= 1:
                if not lo <= quantity <= hi:
                    return False
                expected = base * max(floor, 1.0 - factor * math.log1p(quantity / hi))
                if abs(reserve - expected) > 1e-6 * base:
                    return False
            elif not (floor * base - 1e-9 <= reserve <= base + 1e-9):
                return False
        return True
    except Exception:
        return False


def expected_min(n: float, lam: float) -> float:
    """E[min(n, X)], X ~ Poisson(lam): units sold when `lam` buyers are expected and n units are held."""
    if n <= 0.0 or lam <= 0.0:
        return 0.0
    if lam >= 4.0 * n + 12.0:
        return float(n)
    if n >= lam + 6.0 * math.sqrt(lam) + 3.0:
        return float(lam)
    if n <= 3.0:
        e = math.exp(-lam)
        if n <= 1.0:
            return n * (1.0 - e)
        if n <= 2.0:
            return 2.0 - e * (2.0 + lam)
        return 3.0 - e * (3.0 + 2.0 * lam + 0.5 * lam * lam)
    sigma = math.sqrt(lam)
    z = (lam - n) / sigma
    tail = sigma * (_INV_SQRT_2PI * math.exp(-0.5 * z * z) + z * 0.5 * (1.0 + math.erf(z / _SQRT2)))
    return max(0.0, min(float(n), lam - tail))


def _pred_sum(rows_f: list, w_mid: float) -> float:
    """T60: sum(w * expected_min(n, la / (a + w_mid))) with expected_min inlined.

    Same branches and float operations as expected_min, same summation (builtin sum over the
    terms in the same order), so the result is bit-identical; ~2x faster (no call per row)."""
    sqrt, exp, erf = math.sqrt, math.exp, math.erf
    terms = []
    append = terms.append
    for w, la, a, n, c4 in rows_f:
        lam = la / (a + w_mid)
        if n <= 0.0 or lam <= 0.0:
            v = 0.0
        elif lam >= c4:
            v = float(n)
        else:
            sigma = sqrt(lam)
            if n >= lam + 6.0 * sigma + 3.0:
                v = float(lam)
            elif n <= 3.0:
                e = exp(-lam)
                if n <= 1.0:
                    v = n * (1.0 - e)
                elif n <= 2.0:
                    v = 2.0 - e * (2.0 + lam)
                else:
                    v = 3.0 - e * (3.0 + 2.0 * lam + 0.5 * lam * lam)
            else:
                z = (lam - n) / sigma
                tail = sigma * (_INV_SQRT_2PI * exp(-0.5 * z * z) + z * 0.5 * (1.0 + erf(z / _SQRT2)))
                v = max(0.0, min(float(n), lam - tail))
        append(w * v)
    return sum(terms)


class KnownMarket:
    """Pricing and stocking for a market whose customers are known (see module docstring)."""

    def __init__(self, horizon: int, params: dict) -> None:
        self.horizon = int(horizon)
        self.p = params
        self.beta = BETA
        self.goods = list(RECIPES)
        self.tiers: dict[str, list[tuple[float, float, float]]] = {g: [] for g in self.goods}
        for share, prefs, wtp in SEGMENTS:
            total = float(sum(prefs.values()))
            for good, weight in prefs.items():
                lo, hi = wtp[good]
                self.tiers[good].append((share * weight / total, lo, hi))
        self.top = {g: max(hi for _, _, hi in t) for g, t in self.tiers.items()}
        # Candidate prices: a geometric grid plus every tier's lower bound (profit often peaks at a kink).
        step = float(params["km_grid_step"])
        self.cands: dict[str, list[tuple[float, float, float]]] = {}
        for good, tiers in self.tiers.items():
            points = {lo for _, lo, _ in tiers}
            price = 12.0
            while price < self.top[good]:
                points.add(price)
                price *= step
            self.cands[good] = [(q, self.able(good, q), math.exp(-self.beta * q)) for q in sorted(points)]
        self.records: dict[str, list[tuple[int, float, int, int]]] = {g: [] for g in self.goods}
        self.weight: dict[str, float] = {}       # last rival weight W per good
        self.share: dict[str, float] = {}        # last modelled share per good
        self.unit_value: dict[str, float] = {}   # last value of a held unit (<= cost)
        self.last_price: dict[str, float] = {}
        self.cap_hist: dict[str, list[float]] = {}
        self.strikes = 0
        self.ok = True

    # ------------------------------------------------------------ known demand
    @staticmethod
    def customers(turn: int) -> int:
        return max(0, int(CUSTOMERS_BASE + CUSTOMERS_AMP * math.sin(turn / CUSTOMERS_PERIOD)))

    def able(self, good: str, price: float) -> float:
        """Share of all customers that want `good` and can pay `price`."""
        total = 0.0
        for frac, lo, hi in self.tiers[good]:
            if price <= lo:
                total += frac
            elif price < hi:
                total += frac * (hi - price) / (hi - lo)
        return total

    # ------------------------------------------------------------ observations
    def observe(self, turn: int, good: str, price: float, offered: int, sold: int) -> None:
        if good not in self.records or offered <= 0 or not price > 0.0:
            return
        recs = self.records[good]
        recs.append((int(turn), float(price), int(offered), int(sold)))
        if len(recs) > 24:
            del recs[:-24]
        # Sales the published demand cannot produce: this is not the market we know.
        if sold > 3.0 * self.customers(turn) * self.able(good, price) + 8.0:
            self.strikes += 1
            if self.strikes >= 2:
                self.ok = False
        if self.p.get("drift_on", False):
            # T67 lever 3: more sold than the published demand could give us ALONE (no rival), a
            # few times within a window: more customers or higher valuations than published.
            alone = expected_min(offered, self.customers(turn) * self.able(good, price))
            if sold > float(self.p["drift_mult"]) * alone + float(self.p["drift_abs"]):
                hits = getattr(self, "drift_hits", [])
                hits.append(int(turn))
                self.drift_hits = [t for t in hits if turn - t < int(self.p["drift_window"])]
                if len(self.drift_hits) >= int(self.p["drift_strikes"]):
                    self.ok = False

    def watch_rivals(self, public_capital: dict, me: str | None) -> set[str]:
        """Rivals whose cash has grown lately: only their stock counts as live offers."""
        live: set[str] = set()
        for team, capital in (public_capital or {}).items():
            if team == me:
                continue
            hist = self.cap_hist.setdefault(team, [])
            hist.append(float(capital))
            if len(hist) > 9:
                del hist[0]
            if len(hist) >= 4 and hist[-1] > hist[0] + 1e-6:
                live.add(team)
        return live

    def rival_weight(self, good: str, turn: int, prior: float) -> float:
        """W for `good`: weighted moment match of modelled to observed sales over the last turns."""
        p = self.p
        omega = float(p["km_forget"])
        window = int(p["km_window"])
        lo_w, hi_w = 1e-9, 1e5
        rows = []
        target = 0.0
        ceiling = 0.0
        info = 0.0
        for t, price, offered, sold in self.records[good]:
            age = turn - 1 - t
            if age < 0 or age >= window:
                continue
            w = omega ** age
            lam = self.customers(t) * self.able(good, price)
            a = offered * math.exp(-self.beta * price)
            rows.append((w, lam, a, offered))
            target += w * min(sold, offered)
            ceiling += w * expected_min(offered, lam)
            info += w * lam
        if not rows or ceiling <= 1e-9:
            return prior
        if target >= 0.97 * ceiling:
            fit = lo_w
        else:
            target = max(target, 0.15 * min(1.0, ceiling))  # no sale is weak evidence, not proof
            lo, hi = math.log(lo_w), math.log(hi_w)
            fast = bool(p.get("km_fast", False))
            if fast:  # T60: same floats, same order (lam * a is evaluated first in the original too)
                rows_f = [(w, lam * a, a, n, 4.0 * n + 12.0) for w, lam, a, n in rows]
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                w_mid = math.exp(mid)
                if fast:
                    pred = _pred_sum(rows_f, w_mid)
                else:
                    pred = sum(w * expected_min(n, lam * a / (a + w_mid)) for w, lam, a, n in rows)
                if pred > target:
                    lo = mid
                else:
                    hi = mid
            fit = math.exp(0.5 * (lo + hi))
        k0 = float(p["km_prior_weight"])
        if prior > 0.0 and k0 > 0.0:
            blend = (info * math.log(max(fit, lo_w)) + k0 * math.log(max(prior, lo_w))) / (info + k0)
            fit = math.exp(blend)
        return fit

    # ------------------------------------------------------------ decisions
    def best_price(self, good: str, turn: int, n: float, value: float, weight: float) -> tuple[float, float, float]:
        """(price, expected sales, share) maximising (price - value) x expected sales with n offers."""
        customers = self.customers(turn)
        floor = value * 1.02
        best = (max(floor, 1.0), 0.0, 0.0)
        best_profit = -1.0
        for price, able, expw in self.cands[good]:
            if price < floor:
                continue
            a = n * expw
            share = a / (a + weight)
            sales = expected_min(n, customers * able * share)
            profit = (price - value) * sales
            if profit > best_profit:
                best_profit = profit
                best = (price, sales, share)
        return best

    def plan(self, turn: int, inventory: dict, cost: dict, capital: float,
             public_inventories: dict, public_capital: dict, me: str | None) -> tuple[dict, dict]:
        """Prices and stock targets for this turn."""
        p = self.p
        beta = self.beta
        if turn > self.horizon:
            self.horizon += 60  # the game outlived the known length: plan in further blocks of 60
        left = max(1, self.horizon - turn + 1)  # selling turns left, this one included
        live = self.watch_rivals(public_capital, me)
        customers = self.customers(turn)
        hurdle = 1.0 + float(p["km_hurdle"])

        prices: dict[str, float] = {}
        need: dict[str, tuple[float, float, float, float, int]] = {}
        for good in self.goods:
            c = float(cost.get(good, 0.0))
            if c <= 0.0:
                continue
            held = int(inventory.get(good, 0))
            ref = self.last_price.get(good, c + 1.0 / beta)
            rival_units = 0
            for team, inv in (public_inventories or {}).items():
                if team != me and team in live:
                    rival_units += int(inv.get(good, 0))
            w_units = rival_units * math.exp(-beta * (c + 1.0 / beta))
            weight = self.rival_weight(good, turn, max(w_units, 1e-9))
            weight = max(weight, float(p["km_unit_floor"]) * w_units)
            self.weight[good] = weight

            # Value of one held unit: replacement cost, or less once the stock cannot pay back in time.
            n_now = max(held, 1)
            price0, sales0, share0 = self.best_price(good, turn, n_now, c, weight)
            value = c
            if held > 0:
                marginal = (sales0 / n_now) * (1.0 - share0) if sales0 < 0.98 * n_now else 1.0
                value = min(c, left * price0 * marginal)
            self.unit_value[good] = value

            # Depth: offers that maximise remaining profit against rival weight R (in our offers).
            a1 = math.exp(-beta * price0)
            rivals = weight / a1 if a1 > 0.0 else 0.0
            lam_all = customers * self.able(good, price0)
            base = lam_all * rivals * left * max(price0 - c, 0.0) / c  # sales are replaced: margin, not price
            need[good] = (base, rivals, lam_all, c, held)
            prices[good] = price0
            self.share[good] = share0

        # Cash: one hurdle rate for all goods, raised until the plan fits the budget.
        budget = max(0.0, float(p["km_budget"]) * capital)

        def targets_at(rate: float) -> dict[str, int]:
            out = {}
            for good, (base, rivals, lam_all, c, held) in need.items():
                depth = math.sqrt(max(base / rate, 0.0)) - rivals
                n_served = max(depth, 1.0)
                share = n_served / (n_served + rivals) if rivals > 0.0 else 1.0
                lam = lam_all * share
                flow = lam + float(p["km_flow_sd"]) * math.sqrt(lam) if lam > 0.05 else 0.0
                target = max(depth, flow)
                if left <= 1:
                    target = min(target, lam + 1.0)
                if prices[good] <= c * 1.02:
                    target = 0.0
                out[good] = int(math.ceil(max(target, 0.0)))
            return out

        def spend(tg: dict[str, int]) -> float:
            return sum(max(0, t - need[g][4]) * need[g][3] for g, t in tg.items())

        targets = targets_at(hurdle)
        if spend(targets) > budget:
            lo, hi = math.log(hurdle), math.log(hurdle) + 14.0
            for _ in range(36):
                mid = 0.5 * (lo + hi)
                if spend(targets_at(math.exp(mid))) > budget:
                    lo = mid
                else:
                    hi = mid
            targets = targets_at(math.exp(hi))

        # Final price for what will be on the shelf.
        for good, (base, rivals, lam_all, c, held) in need.items():
            n = max(targets.get(good, 0), held)
            if n <= 0:
                continue
            value = self.unit_value.get(good, c) if targets.get(good, 0) <= held else c
            price, _, share = self.best_price(good, turn, n, value, self.weight[good])
            prices[good] = price
            self.share[good] = share
            self.last_price[good] = price
        return prices, targets
