"""Bayesian demand curve for one finished good.

Model (per turn, at my posted price p):

    buyers(p) ~ Poisson(A * S(p)),      S(p) = exp(-(p / s) ** k)

* ``A`` (buyers per turn reaching me) has a Gamma(a0, b0) prior and is
  integrated out analytically, so zero-sale turns are informative.
* ``(s, k)`` live on a discrete grid; ``s`` has a log-normal prior centred on a
  multiple of the good's reference cost, ``k`` is uniform.  Large ``k`` gives a
  cliff-shaped curve, which also captures "a rival undercuts above price X".
* Observations are discounted geometrically by age (non-stationarity: rivals
  adapt, the customer count oscillates).

Pricing uses a mix of Thompson sampling (exploration) and the posterior-mean
expected profit (exploitation).  Everything is plain numpy and costs well under
a millisecond per good.
"""

from __future__ import annotations

import math
import random
from statistics import NormalDist

import numpy as np

_NORMAL = NormalDist()


def poisson_quantile(lam: float, ratio: float) -> int:
    """Smallest k with P(Poisson(lam) <= k) >= ratio."""
    if not lam > 0.0:
        return 0
    ratio = min(max(ratio, 0.0), 0.999)
    if lam > 50.0:
        z = _NORMAL.inv_cdf(max(ratio, 1e-6))
        return max(0, int(math.ceil(lam + z * math.sqrt(lam))))
    k = 0
    pmf = math.exp(-lam)
    cdf = pmf
    limit = int(lam + 12.0 * math.sqrt(lam) + 20.0)
    while cdf < ratio and k < limit:
        k += 1
        pmf *= lam / k
        cdf += pmf
    return k


class DemandModel:
    """Posterior over demand curves for a single good."""

    def __init__(self, scale: float, params: dict, stretch: float = 1.0) -> None:
        self.params = params
        self.scale = float(scale)
        self.stretch = float(stretch)
        # A stretched grid only extends upwards; resolution per decade is kept.
        widen = 1.0 + math.log(self.stretch) / math.log(params["s_max"] / params["s_min"])
        shapes = np.asarray(params["shapes"], dtype=float)
        scales = np.geomspace(
            params["s_min"] * self.scale,
            params["s_max"] * self.scale * self.stretch,
            int(round(params["n_scales"] * widen)),
        )
        self.n_scales = scales.size
        self.n_shapes = shapes.size
        self.s = np.repeat(scales, shapes.size)
        self.k = np.tile(shapes, scales.size)
        z = np.log(self.s / (params["prior_center"] * self.scale)) / params["prior_sd"]
        self.log_prior = -0.5 * z * z
        self.a0 = float(params["volume_prior"]) * float(params["volume_strength"])
        self.b0 = float(params["volume_strength"])
        widen_p = 1.0 + math.log(self.stretch) / math.log(params["p_max"] / params["p_min"])
        self.prices = np.geomspace(
            params["p_min"] * self.scale,
            params["p_max"] * self.scale * self.stretch,
            int(round(params["n_prices"] * widen_p)),
        )
        ratio = self.prices[None, :] / self.s[:, None]
        self.surv_grid = np.exp(-np.power(ratio, self.k[:, None]))

        self.obs_turn: list[int] = []
        self.obs_price: list[float] = []
        self.obs_y: list[float] = []
        self.obs_sold: list[int] = []
        self.obs_cens: list[bool] = []

        self._post_turn: int | None = None
        self.weights = np.exp(self.log_prior - self.log_prior.max())
        self.weights /= self.weights.sum()
        self.a_post = self.a0
        self.b_post = np.full(self.s.size, self.b0)
        self.n_eff = 0.0

    # ------------------------------------------------------------------ data
    def add(self, turn: int, price: float, sold: int, censored: bool) -> None:
        if not (price > 0.0 and math.isfinite(price)):
            return
        y = float(sold)
        if censored:  # sold out: true demand was larger than what we sold
            y += float(self.params["censor_frac"]) * sold + float(self.params["censor_bonus"])
        self.obs_turn.append(int(turn))
        self.obs_price.append(float(price))
        self.obs_y.append(y)
        self.obs_sold.append(int(sold))
        self.obs_cens.append(bool(censored))
        max_obs = int(self.params["max_obs"])
        if len(self.obs_turn) > max_obs:
            del self.obs_turn[:-max_obs]
            del self.obs_price[:-max_obs]
            del self.obs_y[:-max_obs]
            del self.obs_sold[:-max_obs]
            del self.obs_cens[:-max_obs]
        self._post_turn = None

    def rescaled(self, factor: float) -> "DemandModel":
        """A copy whose grid reaches `factor` times higher, keeping the data."""
        clone = DemandModel(self.scale, self.params, self.stretch * factor)
        clone.obs_turn = list(self.obs_turn)
        clone.obs_price = list(self.obs_price)
        clone.obs_y = list(self.obs_y)
        clone.obs_sold = list(self.obs_sold)
        clone.obs_cens = list(self.obs_cens)
        return clone

    def price_bounds(self, turn: int, floor: float) -> tuple[float | None, float | None]:
        """Trust region for this turn's price.

        Returns ``(fixed_price, upper)``: a fixed price during cold start / dry
        spells, otherwise ``None`` and the highest price we may try, which is
        `up_factor` above the best price that actually sold recently.  This
        stops the classic failure where flat-looking noisy demand makes the
        model chase absurd prices.
        """
        p = self.params
        window = int(p["trust_window"])
        recent = [
            (price, cens)
            for t, price, sold, cens in zip(self.obs_turn, self.obs_price, self.obs_sold, self.obs_cens)
            if sold > 0 and turn - t <= window
        ]
        if recent:
            best_price, sold_out = max(recent)
            factor = float(p["sellout_up_factor"]) if sold_out else float(p["up_factor"])
            return None, max(best_price * factor, floor)
        if not self.obs_turn:
            return max(float(p["cold_mult"]) * self.scale, floor), None
        return max(self.obs_price[-1] * float(p["dry_factor"]), floor), None

    # ------------------------------------------------------------- posterior
    def update_posterior(self, turn: int) -> None:
        if self._post_turn == turn:
            return
        self._post_turn = turn
        if not self.obs_turn:
            logpost = self.log_prior.copy()
            self.a_post = self.a0
            self.b_post = np.full(self.s.size, self.b0)
            self.n_eff = 0.0
        else:
            prices = np.asarray(self.obs_price, dtype=float)
            y = np.asarray(self.obs_y, dtype=float)
            age = turn - np.asarray(self.obs_turn, dtype=float)
            w = np.power(float(self.params["discount"]), np.maximum(age, 0.0))
            power = np.power(prices[None, :] / self.s[:, None], self.k[:, None])
            exposure = np.exp(-power) @ w
            wy = w * y
            total_y = float(wy.sum())
            loglik = -(power @ wy)
            self.a_post = self.a0 + total_y
            self.b_post = self.b0 + exposure
            evidence = loglik - self.a_post * np.log(self.b_post)
            logpost = self.log_prior + evidence / float(self.params["temp"])
            self.n_eff = float(w.sum())
        logpost = logpost - logpost.max()
        weights = np.exp(logpost)
        self.weights = weights / weights.sum()

    def top_scale_mass(self) -> float:
        """Posterior mass on the three largest `s` values (grid too narrow?)."""
        per_scale = self.weights.reshape(self.n_scales, self.n_shapes).sum(axis=1)
        return float(per_scale[-3:].sum())

    # -------------------------------------------------------------- queries
    def mean_curve(self) -> np.ndarray:
        """Posterior-mean buyers per turn on the price grid."""
        volume = self.a_post / self.b_post
        return (self.weights * volume) @ self.surv_grid

    def demand_mean(self, price: float) -> float:
        surv = np.exp(-np.power(price / self.s, self.k))
        volume = self.a_post / self.b_post
        return float(np.dot(self.weights * volume, surv))

    def explore_probability(self) -> float:
        p = self.params
        return max(
            float(p["min_explore"]),
            1.0 / (1.0 + self.n_eff / float(p["explore_halflife"])),
        )

    def choose_price(self, cost: float, floor: float, turn: int) -> float:
        """Profit-maximising grid price inside the trust region (Thompson or greedy)."""
        fixed, upper = self.price_bounds(turn, floor)
        if fixed is not None:
            return float(fixed)
        valid = self.prices >= floor
        if upper is not None:
            valid &= self.prices <= upper
        if not valid.any():
            return float(floor if upper is None else max(floor, min(upper, floor * 1.5)))
        margin = self.prices - cost
        if random.random() < self.explore_probability():
            u = random.random()
            cumulative = np.cumsum(self.weights)
            index = int(np.searchsorted(cumulative, u * cumulative[-1]))
            index = min(max(index, 0), self.s.size - 1)
            curve = self.surv_grid[index]
        else:
            curve = self.mean_curve()
        profit = np.where(valid, margin * curve, -np.inf)
        best = int(np.argmax(profit))
        if not np.isfinite(profit[best]) or profit[best] <= 0.0:
            return float(max(floor, self.prices[valid][0]))
        price = float(self.prices[best])
        # Local jitter: cheap finite-difference information about the slope.
        if random.random() < float(self.params["jitter_prob"]):
            step = float(self.params["jitter_size"])
            price *= (1.0 - step) if random.random() < float(self.params["jitter_down_prob"]) else (1.0 + step)
            if upper is not None:
                price = min(price, upper)
            price = max(price, floor)
        return price

    def last_sellout(self, turn: int) -> int:
        """Units sold last turn if we sold out then, else 0."""
        if self.obs_turn and self.obs_turn[-1] == turn - 1 and self.obs_cens[-1]:
            return self.obs_sold[-1]
        return 0

    def has_recent_sale(self, turn: int) -> bool:
        window = int(self.params["trust_window"])
        if self.params.get("recent_fast", False):
            # T60: same pairs as zip() (index i with i), scanned newest first: the answer of any()
            # does not depend on the order, and a recent sale is usually among the last entries.
            turns, solds = self.obs_turn, self.obs_sold
            for i in range(min(len(turns), len(solds)) - 1, -1, -1):
                if solds[i] > 0 and turn - turns[i] <= window:
                    return True
            return False
        return any(
            sold > 0 and turn - t <= window for t, sold in zip(self.obs_turn, self.obs_sold)
        )


class ExpoDemandModel(DemandModel):
    """Log-linear demand  buyers(p) ~ Poisson(exp(alpha - beta * p / scale)).

    A two-parameter Poisson regression (log link) fitted by Fisher scoring on
    discounted observations with a Gaussian prior on (alpha, log beta).  With
    exponential demand the profit-maximising price is simply
    ``cost + scale / beta``; Thompson sampling uses the Laplace posterior.
    Unlike the Weibull mixture it extrapolates elasticity to *lower* prices,
    which is what finds the volume that undercutting rivals leave on the table.
    """

    def __init__(self, scale: float, params: dict, stretch: float = 1.0) -> None:
        self.params = params
        self.scale = float(scale)
        self.stretch = 1.0
        self.obs_turn = []
        self.obs_price = []
        self.obs_y = []
        self.obs_sold = []
        self.obs_cens = []
        self._post_turn = None
        self.n_eff = 0.0
        self.alpha0 = math.log(float(params["volume_prior"]))
        self.theta0 = -math.log(float(params["expo_markup"]))  # beta0 = 1 / markup
        self.var_alpha = float(params["expo_alpha_sd"]) ** 2
        self.var_theta = float(params["expo_theta_sd"]) ** 2
        self.mean = np.array([self.alpha0, self.theta0])
        self.cov = np.diag([self.var_alpha, self.var_theta])

    def rescaled(self, factor: float) -> "ExpoDemandModel":
        return self

    def top_scale_mass(self) -> float:
        return 0.0

    def update_posterior(self, turn: int) -> None:
        if self._post_turn == turn:
            return
        self._post_turn = turn
        if not self.obs_turn:
            self.mean = np.array([self.alpha0, self.theta0])
            self.cov = np.diag([self.var_alpha, self.var_theta])
            self.n_eff = 0.0
            return
        x = np.asarray(self.obs_price, dtype=float) / self.scale
        y = np.asarray(self.obs_y, dtype=float)
        age = turn - np.asarray(self.obs_turn, dtype=float)
        w = np.power(float(self.params["discount"]), np.maximum(age, 0.0))
        self.n_eff = float(w.sum())
        alpha, theta = float(self.mean[0]), float(self.mean[1])
        info = np.eye(2)
        for _ in range(12):
            beta = math.exp(theta)
            eta = np.clip(alpha - beta * x, -30.0, 30.0)
            mu = np.exp(eta)
            resid = w * (y - mu)
            grad_a = float(resid.sum()) - (alpha - self.alpha0) / self.var_alpha
            grad_t = float((resid * (-beta * x)).sum()) - (theta - self.theta0) / self.var_theta
            wm = w * mu
            i_aa = float(wm.sum()) + 1.0 / self.var_alpha
            i_at = -float((wm * beta * x).sum())
            i_tt = float((wm * (beta * x) ** 2).sum()) + 1.0 / self.var_theta
            info = np.array([[i_aa, i_at], [i_at, i_tt]])
            try:
                step = np.linalg.solve(info, np.array([grad_a, grad_t]))
            except np.linalg.LinAlgError:
                break
            step = np.clip(step, -1.0, 1.0)  # damped Fisher scoring
            alpha += float(step[0])
            theta += float(step[1])
            theta = min(max(theta, -8.0), 8.0)
            if abs(step[0]) < 1e-4 and abs(step[1]) < 1e-4:
                break
        self.mean = np.array([alpha, theta])
        try:
            self.cov = np.linalg.inv(info)
        except np.linalg.LinAlgError:
            self.cov = np.diag([self.var_alpha, self.var_theta])

    def demand_mean(self, price: float) -> float:
        alpha, theta = float(self.mean[0]), float(self.mean[1])
        eta = alpha - math.exp(theta) * price / self.scale
        return math.exp(min(max(eta, -30.0), 30.0))

    def choose_price(self, cost: float, floor: float, turn: int) -> float:
        fixed, upper = self.price_bounds(turn, floor)
        if fixed is not None:
            return float(fixed)
        theta = float(self.mean[1])
        if random.random() < self.explore_probability():
            sd = math.sqrt(max(float(self.cov[1, 1]), 0.0))
            theta = theta + sd * random.gauss(0.0, 1.0)
        price = cost + self.scale / math.exp(min(max(theta, -8.0), 8.0))
        if random.random() < float(self.params["jitter_prob"]):
            step = float(self.params["jitter_size"])
            price *= (1.0 - step) if random.random() < float(self.params["jitter_down_prob"]) else (1.0 + step)
        if upper is not None:
            price = min(price, upper)
        return float(max(price, floor))


class TicketExpoModel(ExpoDemandModel):
    """Expo demand with the number of our offers n.

        buyers(p, n) ~ Poisson(exp(alpha + gamma * ln n - beta * p / scale))

    Each listing is a separate offer in the customers' logit choice, so more
    offers raise our share; gamma (prior ~0.7, clipped to [0, gamma_max]) says
    by how much.  Old n = 1 data is unchanged (ln 1 = 0).  The optimal price
    does not depend on n (exponential demand), so only forecasts use gamma.
    """

    def __init__(self, scale: float, params: dict, stretch: float = 1.0) -> None:
        super().__init__(scale, params, stretch)
        self.obs_n: list[int] = []
        self.gamma0 = float(params["gamma_prior"])
        self.var_gamma = float(params["gamma_sd"]) ** 2
        self.gamma_max = float(params["gamma_max"])
        self.mean = np.array([self.alpha0, self.theta0, self.gamma0])
        self.cov = np.diag([self.var_alpha, self.var_theta, self.var_gamma])

    def add(self, turn: int, price: float, sold: int, censored: bool, n: int = 1) -> None:
        if not (price > 0.0 and math.isfinite(price)):
            return  # same rejection rule as DemandModel.add
        super().add(turn, price, sold, censored)
        self.obs_n.append(max(1, int(n)))
        if len(self.obs_n) > len(self.obs_turn):
            del self.obs_n[: len(self.obs_n) - len(self.obs_turn)]

    @property
    def gamma(self) -> float:
        if float(self.params["fix_gamma"]) >= 0.0:
            return float(self.params["fix_gamma"])
        return float(self.mean[2])

    def update_posterior(self, turn: int) -> None:
        if self._post_turn == turn:
            return
        fit_key = (len(self.obs_turn), self.obs_turn[-1] if self.obs_turn else None)
        if self._post_turn is not None and fit_key == getattr(self, "_fit_key", None):
            # No new data: discounting scales all weights alike, keep the fit.
            self._post_turn = turn
            age = turn - np.asarray(self.obs_turn, dtype=float)
            self.n_eff = float(np.power(float(self.params["discount"]), np.maximum(age, 0.0)).sum())
            return
        self._fit_key = fit_key
        self._post_turn = turn
        if not self.obs_turn:
            self.mean = np.array([self.alpha0, self.theta0, self.gamma0])
            self.cov = np.diag([self.var_alpha, self.var_theta, self.var_gamma])
            self.n_eff = 0.0
            return
        x = np.asarray(self.obs_price, dtype=float) / self.scale
        y = np.asarray(self.obs_y, dtype=float)
        ln_n = np.log(np.asarray(self.obs_n[-len(self.obs_turn):], dtype=float))
        if ln_n.size != x.size:  # defensive: misaligned history -> treat as n = 1
            ln_n = np.zeros_like(x)
        age = turn - np.asarray(self.obs_turn, dtype=float)
        w = np.power(float(self.params["discount"]), np.maximum(age, 0.0))
        self.n_eff = float(w.sum())
        alpha, theta, gamma = (float(v) for v in self.mean)  # warm start
        prior_mean = np.array([self.alpha0, self.theta0, self.gamma0])
        prior_prec = np.array([1.0 / self.var_alpha, 1.0 / self.var_theta, 1.0 / self.var_gamma])
        prior_diag = np.diag(prior_prec)
        info = prior_diag
        feats = np.empty((3, x.size))
        feats[0] = 1.0
        feats[2] = ln_n
        vec = np.empty(3)
        for _ in range(4):  # few steps: warm-started from last turn's fit (latency under settrace)
            beta = math.exp(theta)
            bx = beta * x
            mu = np.exp(np.minimum(np.maximum(alpha + gamma * ln_n - bx, -30.0), 30.0))
            resid = w * (y - mu)
            feats[1] = -bx  # d eta / d (alpha, theta, gamma)
            vec[0], vec[1], vec[2] = alpha, theta, gamma
            grad = feats @ resid - prior_prec * (vec - prior_mean)
            info = (feats * (w * mu)) @ feats.T + prior_diag
            try:
                step = np.linalg.solve(info, grad)
            except np.linalg.LinAlgError:
                break
            s0 = min(max(float(step[0]), -1.0), 1.0)
            s1 = min(max(float(step[1]), -1.0), 1.0)
            s2 = min(max(float(step[2]), -1.0), 1.0)
            alpha += s0
            theta = min(max(theta + s1, -8.0), 8.0)
            gamma = min(max(gamma + s2, 0.0), self.gamma_max)
            if max(abs(s0), abs(s1), abs(s2)) < 1e-3:
                break
        self.mean = np.array([alpha, theta, gamma])
        try:
            self.cov = np.linalg.inv(info)
        except np.linalg.LinAlgError:
            self.cov = np.diag([self.var_alpha, self.var_theta, self.var_gamma])

    def demand_mean(self, price: float, n: int = 1) -> float:
        alpha, theta = float(self.mean[0]), float(self.mean[1])
        eta = alpha + self.gamma * math.log(max(1, int(n))) - math.exp(theta) * price / self.scale
        return math.exp(min(max(eta, -30.0), 30.0))
