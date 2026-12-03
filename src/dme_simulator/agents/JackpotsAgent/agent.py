"""JackpotsAgent: team jackpots' final submission to the AIRIC Dynamic Pricing hackathon
(uploaded to the portal as ``final_best_ema``).

Every turn the agent returns three things: sealed bids for raw materials, assembly orders,
and sale listings.  Each turn is routed to one of three planners:

* Known-market engine (expert.py).  The official ``default`` market is recognised on turn 1
  from its goods, recipes and the exact reserve prices of the first lots.  It is then priced
  and stocked from the published customer model; the rivals reduce to one weight per good,
  estimated from our own sales.  Sales that the published model cannot produce switch the
  engine off.
* Production-cap rules (``_plan_capped``).  When a small production cap binds, every unit of
  capacity goes to the good whose units really sell for the most over cost, and each good's
  shelf is a price ladder steered so that about 1 / depth of it sells per turn: scarce units
  wait for the customers who pay most.
* General rules (``_plan_generic``).  A Bayesian demand model per good (demand.py), a price
  tracker for markets that buy everything, a ticket-based stocking rule (every listing is one
  more offer in the customers' logit choice, so depth buys market share), a high-price shelf
  and side-by-side price tests on a few listings.

Shared by all three: one bid per planned use of a material, each capped by what that use is
worth, with a learned markup over the reserve (bidding.py) and value caps for materials that
stay scarce; a per-turn cash budget; horizon handling for a game whose length is never told
to the agent; and a run-down of stock before a known end (inventory is worth nothing at the
end).

The agent reads only its Observation, its GoodsConfig and its own memory.  Any internal error
falls back to a safe decision (list current stock, no bids), and automatic garbage collection
is held during decide() so that a collection cannot push a decision past the 100 ms deadline.

Every behaviour sits behind a named parameter in DEFAULT_PARAMS.  Settings specific to the four
public portal scenarios are confined to two tables keyed by their exact starting capital
(``horizon_table``, ``profile_table``); any other scenario plays the general rules.  The design,
its evolution and the evidence behind it are described in docs/index.html.
"""

from __future__ import annotations

import gc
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
from .demand import DemandModel, ExpoDemandModel, TicketExpoModel, poisson_quantile
from .expert import DEFAULT_CAPITAL, DEFAULT_TURNS, KnownMarket, matches_default
from .governor import cash_floor, kappa_for
from .listing import build_listings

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
    "mu_max": 400.0,  # v3: was 20 (a 21 x reserve ceiling locked us out of scarce materials)
    "tick_abs": 0.01,
    "tick_rel": 0.002,
    "shadow_kappa": 0.2,
    # T40 (Emanuele): bid cap grows with how short we were left on this material
    # (EMA of the unfilled fraction of our bids): kappa = shadow_kappa + kappa_short * short.
    # Capped at kappa_max (< 1) so one material never costs more than that share of the margin.
    # Board kit, same match vs Agent_Fra_3: seasonal +78-86 % cash, other scenarios within noise.
    "kappa_short": 5.0,
    "kappa_max": 0.9,
    # --- T41 best_res_ema_agent
    "deep_on": True,
    # Deep stock only from this turn on: it pays back after ~50 turns (default board, 24 seeds, mean rank
    # at 40 / 80 / 120 turns: from 0 5.9 / 2.1 / 1.6, from 30 3.7 / 1.5 / 1.4, from 40 2.2 / 2.1 / 1.9; shallow 1.9 / 2.8 / 2.5).
    "deep_from_turn": 30,
    "deep_split_max": 2000,  # offers per good the ticket rule may reach (400 capped the depth in big markets)
    "deep_turns": 150.0,     # stock cap in turns of expected sales (was stock_turns 10)
    # v2 price tracker: while most of what we offer sells, the model price is too low (the demand
    # model is anchored to a markup prior and cannot follow a market that buys everything).
    # Raise the price step by step while sell-through is high, hold in the middle band, step back
    # when it drops; the model price takes over again when the stock stops moving.
    "track_on": True,
    "track_hi": 0.8,
    "track_lo": 0.5,
    "track_up": 0.10,
    "track_fast": 0.35,      # after a complete sell-out
    "track_down": 0.10,
    "track_memory": 10,      # turns a failed price caps further raises
    "flow_mult": 1.2,        # stock target >= this x recent sales per turn (proven goods)
    # Production cap known and the market takes what we offer: build what sells (cap_mult x recent
    # sales per good) instead of a deep stock.
    "cap_mode": True,
    "cap_mult": 1.5,
    "cap_through": 0.5,      # ... only for goods whose offered units mostly sell (EMA of sell-through)
    # Untested goods (probe units) and goods that sold out at a small volume are built first.
    "explore_first": True,
    "explore_share": 0.15,
    "explore_memory": 40,    # turns a found price ceiling keeps a good out of the build-first tier
    "house_phi": 0.8,        # <= 0 switches the house-money cap off
    "house_base": 0.3,
    "opt_on": True,
    "opt_short": 0.2,        # only when we were left short of one of its materials
    "opt_ratio_max": 12.0,
    "budget_frac": 0.7,  # T17/F22 (was 0.9)
    "deny_frac": 0.0,  # T22: no denial bids at any field size (was 0.9 in T17/F22)
    "deny_budget": 0.05,  # T17/F22 (was 0.15)
    "deny_min_short": 0.3,
    # --- robustness
    "slow_call_s": 0.07,
    # --- field size (T18/F23): with >= crowd_n teams in the market (counted
    # from public_capital on the first turn), crowd_params override the
    # values above, except ones passed explicitly to the constructor.
    "crowd_n": 20,  # v3: was 12; the live portal already has 11 players in one market
    # T20/F23 "cash combo": no denial bids, small budget and stock, higher floor.
    # portal50 rank 25.8 -> 5.1 /50; mid20 6.1 -> 2.8; hard unchanged (< crowd_n).
    "crowd_params": {
        "deny_frac": 0.0,
        "budget_frac": 0.2,
        "probe_stock": 1,
        "proven_stock": 1,
        "holding": 2.0,
        "min_markup": 2.0,  # Emanuele: 54-team bigmatch, 2 fresh seed batches: 4.74->4.20, 4.26->3.58 mean rank
        "glut_max": 6.0,  # T22: skip goods rivals already flood (portal50 7.75 -> 5.0)
    },
    # Stop bidding while capital < (1 - cash_guard) x first-turn capital
    # (0 = off).  In big fields most teams lose money (F23).
    "cash_guard": 0.0,
    # T22: don't build a good when rivals already hold > glut_max turns of its
    # observed market sales (from public_inventories).  inf = off.
    "glut_max": math.inf,
    "glut_alpha": 0.4,  # EMA weight for rivals' per-turn shelf outflow
    # ---- Agent_Fra_1 (T24 plan) ------------------------------------------
    # S1 listings: "micro" | "spread" | "off" (= V5Ema)
    "split_mode": "micro",
    "split_max": 8000,  # T38: one offer per held unit (12 in Agent_Fra_1, 1000 in Agent_Fra_3, 2000 in v2); v3: 8000
    "stock_split_max": 12,  # T38: production sizing assumes >= this many offers ...
    "stock_sales_mult": 3.0,  # ... up to this x recent units sold per turn (proven depth)
    "split_floor": 12,  # time guard never cuts the live cap below this
    "listings_max": 40000,  # total offers per turn over all goods (3000 in Agent_Fra_3, 10000 in v2)
    "split_budget_ms": 35.0,  # decisions slower than this halve the live cap
    "split_tick": 0.01,
    "drop_strikes_max": 2,  # rejected-looking turns before split -> off
    # S3 offers-aware demand + ticket stocking
    "demand_model_fra": "ticket",  # "ticket" | "expo" (= V5Ema)
    "gamma_prior": 0.7,
    "gamma_sd": 0.3,
    "gamma_max": 1.2,
    "fix_gamma": -1.0,  # >= 0 pins gamma
    "ticket_stock": True,
    "ticket_rho": 1.5,  # weight on the cost of a unit that never sells
    "lot_feasible": True,
    # S2 cash floor (c_kappa <= 0 -> off).  kappa = c_kappa/sqrt(N): 2.1 % at 50
    # teams, 1.4 % at 120 -- in big fields ending at start + epsilon beats the idle bloc.
    # Default OFF: in 50-team grid tests (10/25 customers, 40/120/400 turns) a
    # floor at -2 % choked spending and cost ~1 k cash at 400 turns; set > 0 to use.
    "c_kappa": 0.0,
    "psi": 0.3,
    # The floor blocks fresh risk but must not freeze a long game: up to
    # reinvest_frac of the last reinvest_turns turns' sales revenue may always
    # be spent (nothing sells -> room 0 again).
    "reinvest_frac": 0.8,
    "reinvest_turns": 5,
    # S4' length-free stocking (v2): the game may last 10 or 400 turns, so no
    # horizon guess.  The end is a constant per-turn risk `hazard_h`; stock is
    # capped at `stock_turns` turns of expected sales; only *overstock* (more
    # than stock_turns of sales held) triggers run-out pricing.
    "hazard_on": True,
    "hazard_h": 1.0 / 30.0,
    "stock_turns": 10.0,  # 50-team grid, 2 seeds x 3 cells: mean rank 3 -> 5.5, 6 -> 4.8, 10 -> 3.7
    "runout_floor_mult": 0.3,  # run-out floor: x floor cost ...
    "runout_sale_mult": 0.5,  # ... or x lowest own recent sale price
    "cap_recover_every": 10,  # let an inferred production cap grow back (+1 every N turns)
    # V6Ema profit-adaptive mode (Emanuele, T25/F29), big fields only: start calm
    # (crowd_params), go bold (base values + scale_params) while the best rivals'
    # equity grows >= scale_on of start capital per turn for scale_persist turns.
    "scale_on": 0.02,
    "scale_off": 0.006,
    "scale_persist": 2,
    "scale_window": 5,
    "scale_top": 3,
    "scale_params": {"min_markup": 2.0},
    # S5 observe_all anchors
    "anchor_on": True,
    "anchor_quantile": 0.75,
    # ---- v3 (T43) ---------------------------------------------------------
    # Known-market engine (expert.py): the official default scenario, recognised on turn 1.
    "expert_on": True,
    "expert_max_teams": 30,   # beyond this the market is another game (first-round fields of 44-54)
    "km_forget": 0.85,        # weight of a turn-old observation in the rival-weight fit
    "km_window": 16,
    "km_prior_weight": 3.0,   # customers' worth of prior (rivals' live stock) in that fit
    "km_unit_floor": 0.3,     # rival weight >= this x (live rivals' units at a competitive price)
    "km_grid_step": 1.04,
    "km_hurdle": 0.3,         # extra return asked of a unit of stock
    "km_budget": 0.9,         # share of cash the stock plan may commit per turn
    "km_flow_sd": 1.3,        # safety stock, in standard deviations of a turn's sales
    "km_mu0": 1.0,            # opening bid markup over reserve (first lots are scarce and worth a lot)
    "km_budget_frac": 0.95,
    # Known portal lengths by start capital (the agent is not told the horizon).  Used for the
    # stock that pays back in the turns left and for running stock down at the end.  Past the
    # assumed end the game is treated as open-ended again.
    "horizon_on": True,
    # v10 (T105): gauntlet capital 420000: 450 (round 1's final length; the portal plays 300, where this costs ~1 %)
    "horizon_table": {12000.0: 120, 420000.0: 450, 40000.0: 300, 1800000.0: 300},
    "long_from_turn": 10,     # deep stock from this turn when >= long_turns are known to remain
    "long_turns": 200,
    "long_house_base": 0.6,
    # Depth against rivals' stock (general logic): every held unit is one offer, rivals' units are
    # public.  With R live rival units and D customers the profit-maximising stock is
    # sqrt(D * R * turns_left * price / cost) - R (best response in a contest for share).
    "depth_on": True,
    "depth_hurdle": 0.3,
    "depth_max": 8000,        # offers per good
    "depth_drop_memory": 8,   # a rival's stock counts while it fell at least once in this many turns
    "depth_through": 0.5,     # only while less than this share of our shelf sells per turn
    # Bids for a material we are left short of: up to value_kappa of what one unit is worth
    # (best proven product price net of its other inputs), instead of reserve + 0.9 x margin
    # (which stops near half of the value when one material is most of the cost).
    "value_cap_on": True,
    "value_short": 0.3,
    "value_persist": 12,      # ... for this many turns in a row (early scarcity passes: supply adapts)
    "value_kappa": 0.85,
    "value_kappa_max": 0.97,  # while still outbid at the cap the share creeps up (a lock-out earns nothing)
    "value_kappa_step": 0.01,
    "scout_units": 2,         # kits bought at any price below scout_cap to learn an unproven good
    "scout_mult": 150.0,      # ... x reserve
    "scout_cash": 0.003,      # ... and this share of cash per turn at most
    # High-price shelf (general logic).  Where most of our shelf sells each turn, cheaper units
    # (ours and the rivals') run out during the turn and the customers who come later take what
    # is left at any price they can pay.  The price tracker cannot find them: between the main
    # price and theirs, sales fall first.  So a few units are offered at multiples of the main
    # price; a rung that sells out holds more next turn, a rung that never sells is dropped and
    # retried later.  Off where less than prem_through of the main shelf sells (a flooded market).
    "prem_on": True,
    "prem_mults": (1.5, 2.25, 3.4),
    "prem_through": 0.5,
    "prem_share": 0.5,        # at most this share of a good's units on the high-price shelf
    "prem_max": 400,          # units per rung
    "prem_idle": 20,          # turns without a sale before a rung is dropped
    "prem_retry": 40,         # turns before a dropped rung is tried again
    "prem_end": 15,           # no high-price shelf in the last turns of a known-length game
    # ---- v4 (T48, REVIEW F41) --------------------------------------------
    # Small production cap (general logic, no scenario constants).  With a cap of a few units per
    # turn the teams make less than the customers want, so a unit is not sold by being cheap: it
    # is sold to the customer who pays most for it, and it may wait for that customer.  (a) Every
    # unit of capacity goes to the good whose units really sell for the most over cost; goods
    # known to earn less get none (v3 kept re-testing them first).  (b) Each good's price rises
    # while more than 1 / cap4_depth of its shelf sells per turn and falls while less does, so a
    # shelf of many turns of sales builds up at a high price (v3 aimed at selling 50-80 % of the
    # shelf every turn).  (c) At a known end the depth shrinks to a turn's sales.  A slide of our
    # prices next to rivals who sit on many turns of stock hands back to the general rules.
    "cap4_on": True,
    "cap4_max": 40,           # largest cap handled this way (larger caps: big markets, general rules; see REVIEW F41)
    "cap4_memory": 40,        # turns without the cap binding before the general rules return
    "cap4_loose": 12.0,       # rivals' live stock, in turns of their capacity, above which a failing price slide ...
    "cap4_fail": 0.2,         # ... (stock-weighted log price cut without a rise in between) hands back to the general rules
    "cap4_tight": 4.0,        # ... until rivals' live stock is back at or below this
    "cap4_step": 0.02,        # price ratio between two steps of the ladder
    "cap4_rungs": 10,         # steps per good (more units than steps: several units per step)
    "cap4_depth": 45.0,       # shelf depth in turns of sales (the share sold per turn is steered to 1 / depth)
    "cap4_depth_open": 5.0,   # ... when the length of the game is unknown (stock left at the end is lost)
    "cap4_runway": 3.0,       # known end: depth <= turns left / runway
    "cap4_ext": False,        # v10: game past the length table: depth as if as many turns again as played remain (False: cap4_depth_open)
    "cap4_up": 0.25,          # log price move after a complete sell-out
    "cap4_down": 0.05,        # log price move after a turn without a sale
    "cap4_start": 4.0,        # first price of an untested good, x cost
    "cap4_ceiling": 60,       # turns a price that failed to sell stops further test units above it
    "cap4_deep": 3.0,         # no build for a shelf beyond this x its target
    "cap4_ema": 0.3,
    "cap4_floor": 0.75,       # cheapest step >= this x the realised price
    "cap4_fade": 0.97,        # realised price per turn without a sale
    "cap4_persist": 3,        # short turns before a material counts as scarce (general rule: 12)
    "cap4_kv": 0.85,          # share of a unit's value bid for a scarce material (as in the general rule)
    "cap4_end": 12,           # ladder flattens and stock runs down in the last turns of a known-length game
    # ---- Agent_Fra_10 (T60) --------------------------------------------------
    "gc_mode": "promote",     # "off" = v4 | "promote" | "defer" | "freeze": no automatic GC inside decide()
    "km_fast": True,          # expert.py rival-weight fit with expected_min inlined (bit-identical; False = v4 code)
    "recent_fast": True,      # demand.py has_recent_sale scanned newest first (same answer; False = v4 code)
    # ---- Agent_Fra_11 (T65) --------------------------------------------------
    "shade_scarce": False,    # 11b: no shading on materials that are scarce or recently short
    "shade_on": True,         # lever 1: bid toward the winning price (bidding.py)
    "shade_mult": 0.6,        # markup x this per fully filled turn (v4: down_mult 0.85)
    "shade_memory": 2,        # turns an outbid level floors the markup (v4: fail_memory 6)
    "spend_on": False,        # lever 2: per-turn spend budget below spend_low x start capital
    "spend_low": 0.5,
    "spend_share": 0.05,      # ... mean recent revenue + this share of cash per turn
    "lf_on": True,             # lever 3a: horizon table only an upper guess for investment
    "lf_wide": False,
    # ---- T70 (from Agent_Fra_15): faster early growth where payback is proven (generic path only)
    "pay_house": True,        # house money may use idle cash down to pay_keep x start once payback is proven
    "pay_deep": True,         # deep stock starts once payback is proven (long branch only)
    "pay_min": 0.1,
    "pay_keep": 0.25,         # 11b: False = guess only for the expert horizon and unknown-end stock cap
    "lf_k": 1.0,              # turns still expected = lf_k x turns played ...
    "lf_min": 20,             # ... at least this many
    "test_on": True,          # lever 3b: cap4 test units only one at a time per good, few at once
    "test_open": 2,           # unsold units of never-sold goods on the shelf at once
    "test_down": 0.15,        # log price cut per turn without a sale while a good never sold
    # ---- Agent_Fra_13 (T67): general path (engine off, cap4 not live) -------------------------
    "open_on": True,          # lever 1: opening bid markup as the engine's (km_mu0): first lots are scarce
    "open_mu": 1.0,
    "disc_on": False,         # lever 2: a good that never sold starts high and steps down until it sells
    "disc_mult": 12.0,        # start price x unit cost (or the best realised price/cost of a sold good, if higher)
    "disc_down": 0.12,        # price cut per turn on the shelf without a sale
    "drift_on": False,        # lever 3: engine off when sales beat the published demand (looser test)
    "drift_mult": 1.5,        # sold > drift_mult x the published demand alone + drift_abs ...
    "drift_abs": 3.0,
    "drift_strikes": 3,       # ... this many times in drift_window turns
    "drift_window": 12,
    "guard_on": True,         # lever 4: general path (engine off, cap4 not live) below guard_low x start capital ...
    "guard_low": 0.5,         # 0.7 cost ~13 % on the gauntlet board (T67 dev2)
    "guard_re": 1.0,          # ... spends at most guard_re x the mean revenue of the last turns (no net cash burn)
    # ---- v5 (T84, Emanuele): price ladder on the general path (engine off, cap4 not live) -------
    "glad_on": True,           # False = Agent_Fra_20
    "glad_step": 1.1,          # ratio between two neighbouring price bins
    "glad_up": 8,              # bins shown above the main price (x 2.1 at step 1.1)
    "glad_min": 12,            # units of a good before any rung is shown
    "glad_share": 0.03,        # first size of a rung, share of the good's units
    "glad_total": 0.5,         # at most this share of the held units off the main price
    "glad_ema": 0.9,           # per-turn memory of the listing-turns offered / units sold per bin
    "glad_evid": 3.0,          # sales a bin would have made at the main shelf's rate before it is judged
    "glad_z": 1.0,             # a bin must beat the main price by this many standard errors of its sales
    "glad_jump": 3,            # bins the main price may climb at once ...
    "glad_drop": 2,            # ... or step down
    "glad_down": 1,            # bins shown below the main price
    "glad_share_down": 0.02,   # size of a rung below the main price, share of the good's units
    "glad_thin": False,        # True: a judged rung below the main price shrinks to one unit
    "glad_base": 20.0,         # listing-turns at the main price before it is compared
    "glad_stale": 15,          # turns without fresh evidence before the held price is given up
    "glad_dead": 0.5,          # (decayed) units sold at the held price below which it is given up
    "glad_fall": 0.25,         # ... or our sales per offer are below this share of rivals' sales per unit of stock
    "glad_flow": 0.5,          # rivals' units sold per turn (EMA) needed for those two tests
    "glad_smin": 5.0,          # (decayed) units a bin must have sold to be judged on its own sales
    "glad_live": 8.0,          # (decayed) units sold at the main price before any rung is shown (~1 per turn)
    "glad_every": 3,           # turns between two moves of the main price / two resizes of a rung
    "glad_hi": 1.1,            # marginal profit of a rung listing vs a main listing: above this the rung grows ...
    "glad_lo": 0.8,            # ... below this it shrinks
    "glad_grow": 1.5,
    "glad_shrink": 0.7,
    "glad_share_max": 0.8,     # cap on our estimated share of the offers customers see
    "glad_idle": 25,           # turns shown without a sale before a rung is closed
    "glad_retry": 40,          # turns before a closed rung is tried again
    "glad_end": 20,            # no ladder in the last turns of a known-length game
    # ---- v6 (REVIEW F45): unknown game length.  horizon_table switches the long-game rules on for four
    # start capitals; with any other capital the agent stayed on the cautious rules (hazard_h, stock <=
    # turns played) and made 6-44 % less on our boards.  rich_on: no table needed: once CASH has reached
    # rich_mult x start (realised; stock at cost does not count) and goods are selling, plan as for a
    # long game, with the cash never again below rich_floor x start.  False = v5.
    "rich_on": True,
    # ---- v7 (T90, REVIEW F46 A): scenario profiles, keyed like horizon_table by the start capital of a published board.
    # seasonal_bottleneck (1.8M): the general rules may invest below half the start capital and hold stock up
    # to the start capital (the portal run that invested its capital before the season made 10.9M, the two
    # that stopped at half of it 6.2M).
    "profile_on": True,
    # v10 (T105): portfolio capital: later run-down under the cap rules (cap4_runway) and cap4_ext (past the table, see _depth)
    # v13 (T108): gauntlet capital: no end-of-game rules before the table length (F51 P: a run-down costs 25-29 % on the portal)
    # v16 (T111): seasonal capital: bids for a scarce material capped, no creep (v13 - v15: 85 % -> 97 %); shelf as v13
    # final (T115): the cap at 60 % of a unit's value (v16: 40 %)
    # final (T116): seasonal: v16's 0.4 again with kappa_max 0.7: in a clear shortage the general cap (reserve + kappa x
    # margin) settles at (reserve + kappa x value) / (1 + kappa): 47 % of the value with 0.9 (above v16's 0.4), 41 % with 0.7.
    # Portfolio: guard_on False (the start, before the cap is found).
    "profile_table": {1800000.0: {"guard_on": False, "long_house_base": 1.0,
                                  "value_kappa": 0.4, "cap4_kv": 0.4, "value_kappa_max": 0.4, "kappa_max": 0.7},
                      40000.0: {"cap4_runway": 1.0, "cap4_ext": True, "guard_on": False},
                      420000.0: {"hold_end": 0, "glad_end": 0, "prem_end": 0}},
    # ---- v7 (T90, REVIEW F46 C): late hold.  Known end, general rules: while more than hold_end turns remain, stock is sized
    # for at least hold_turns turns left (the shelf no longer shrinks from mid-game on); the last hold_end turns
    # are sized as before.
    "hold_on": True,
    "hold_turns": 150,
    "hold_end": 50,
    "hold_min": 200,          # ... only in games known to last at least this many turns (not the 120-turn default)
    # ---- v7 (T90, REVIEW F46 B): surplus reset.  A reserve at or below sr_ratio x the highest reserve seen for a
    # material means units were left over at the supplier: its markup is cut to sr_mu and its outbid memory dropped
    # (a cost estimate frozen at the price of an earlier fight stopped all buying for the rest of the game).
    "sr_on": True,
    "sr_ratio": 0.9,
    # ---- Agent_Fra_24 (T85, Francesco): buy a material when it is cheap.  Supplier reserves fall as
    # unsold stock piles up and raw stock costs nothing to hold, so when a material's reserve is at or
    # below cheap_ratio x the highest reserve seen, bid at about the reserve for cheap_turns turns of
    # its recent use (EMA of planned use), only for materials a positive-margin build needs, with a
    # budget of cheap_frac of the cash left after the normal bids.  Not on the default engine.
    "cheap_on": False,
    "cheap_ratio": 0.7,
    "cheap_turns": 10.0,
    "cheap_frac": 0.3,
    "cheap_from": 20,
    "cheap_ema": 0.2,
    # ---- Agent_Fra_24 (T91, Francesco): the table's length may be wrong (round 1: 450-turn gauntlet
    # and portfolio, the table says 300).  ext_on: once the
    # game outlives the table: the default engine expects as many turns again as played (v7: +60
    # blocks), and the general rules' long-game horizon is up to ext_rich_turns (v7: rich_turns 100).
    # Only after the table length has passed, so the four portal boards cannot change.
    "ext_on": True,
    "ext_rich_turns": 100.0,     # 150 lost 6 % on gauntlet 450 (T91): = rich_turns, i.e. off
    # ---- Agent_Fra_31 (T100): plausible lengths of the official default market (yaml 40, portal 120,
    # round-1 final 240), used only when the known-market engine recognises it on turn 1.  [] = off.
    "km_ladder": [40, 120, 240],
    "km_soft": 6,             # > 0: the first rung acts only in its last km_soft turns (0 = whole rung)
    "km_soft_mid": 0,         # T102 (Fra_33): Fra_31 20 cost 12 % at 120 turns vs a fixed rival, 82k -> 37k on the portal; the same for a rung that is neither the first nor the last (0 = whole rung)
    "km_soft_last": 0,        # T102 (Fra_33): Fra_31 20; the same for the last rung (planning for ext_on's next block before it; 0 = whole rung)
    "sr_mu": 0.05,
    "sr_idle": 2,             # ... only for a material not bid for in this many turns in a row (a freeze, not a fight)
    "sr_from": 20,            # ... and not in the opening turns (opening markup, early carry-over while nobody buys)
    "rich_mult": 2.0,
    "rich_floor": 1.5,        # stock at cost may use only the equity above this x start
    "rich_turns": 100.0,      # turns still expected once rich, at most ...
    "rich_k": 2.0,            # ... and at most this x the turns played (never below the lf guess)
}


class JackpotsAgent(BaseAgent):
    def __init__(self, **overrides) -> None:
        unknown = set(overrides) - set(DEFAULT_PARAMS)
        if unknown:
            raise TypeError(f"unknown JackpotsAgent params: {sorted(unknown)}")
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
        self.res_ref: dict[str, float] = {}   # v7: highest reserve seen per material
        self.sr_idle: dict[str, int] = {}     # v7: turns in a row without any bid for a material
        self.sr_count = 0                     # v7: surplus resets made
        self.prices: dict[str, float] = {}  # last chosen sale price per good
        self.cap_estimate: int | None = None

        self.prev_turn: int | None = None
        self.prev_capital: float | None = None
        self.prev_inventory: dict[str, int] = {}
        self.prev_listings: dict[str, tuple[float, int, int]] = {}  # (mean price, offers, qty)
        self.prev_orders: list[tuple[str, int]] = []
        self.prev_elapsed = 0.0
        self.prev_maybe_dropped = False
        self.prev_public: dict[str, dict[str, int]] = {}
        self.rival_flow: dict[str, float] = {}  # EMA of rivals' units leaving shelves per good
        self.glut: dict[str, float] = {}
        # Agent_Fra_1 state
        self.start_capital = 0.0
        self.peak_cash = 0.0
        self.kappa = math.inf
        self.last_cap_raise = 0
        self.rev_hist: list[float] = []  # our sales revenue per turn (latest last)
        # V6Ema profit-adaptive mode
        self.cap_hist: dict[str, list[float]] = {}
        self.calm: dict = {}
        self.bold: dict = {}
        self.mode = "base"  # base (< crowd_n teams) | calm | bold
        self.growth = 0.0
        self.above = 0
        self.mode_log: list[tuple[int, str]] = []
        self.split_live = str(self.params["split_mode"])
        self.split_cap = int(self.params["split_max"])  # T38 live cap (time guard)
        self.last_sold: dict[str, int] = {}
        self.prev_target: dict[str, int] = {}
        self.track: dict[str, float] = {}
        self.track_eng: dict[str, bool] = {}
        self.track_fail: dict[str, tuple[float, int]] = {}
        self.track_ok: dict[str, tuple[float, int]] = {}
        self.ceiling: dict[str, tuple[float, int]] = {}
        self.through: dict[str, float] = {}  # EMA of the share of offered units sold per turn
        self.drop_strikes = 0
        self.prev_split_used = False
        self.prev_kits_possible = 0
        self.rival_prices: dict[str, list[tuple[int, float]]] = {}  # observe_all only
        self.expert: KnownMarket | None = None  # v3 known-market engine (default scenario)
        self.expert_error = ""
        self.horizon: int | None = None         # known portal length of this scenario, if any
        self.rich_latch = False                 # v6 rich_on: cash has reached rich_mult x start (unknown length)
        self.riv_cap: dict[str, list[float]] = {}  # rivals' recent cash (live-seller filter)
        self.riv_prev: dict[str, dict[str, int]] = {}  # rivals' finished stock last turn
        self.riv_drop: dict[str, dict[str, int]] = {}  # last turn each rival's stock of a good fell
        self.live_units: dict[str, int] = {}    # units of each good held by rivals whose cash grows
        self.short_turns: dict[str, int] = {}   # consecutive turns left short of each material
        self.bottleneck: dict[str, bool] = {}   # material that stayed scarce (sticky)
        self.prem: dict[str, dict[float, dict]] = {}       # good -> multiple -> rung state
        self.prev_prem: dict[str, dict[float, int]] = {}   # good -> {rung price: units offered} last turn
        self.prem_left: dict[str, int] = {}                # high-price units still unsold after last turn
        self.kv: dict[str, float] = {}          # share of a unit's value we may bid for it
        # v4 cap mode
        self.n_live = 0
        self.tight = None                       # EMA of rivals' live stock in turns of their capacity
        self.tight_on = True
        self.cap_turn = -10**6                  # last turn the production cap was seen to bind
        self.cap_live = False
        self.lad: dict[str, dict] = {}          # good -> ladder state (base price, realised price, sales rate)
        self.lad_prev: dict[str, dict[float, int]] = {}  # good -> {price: units offered} last turn
        self.lad_value: dict[str, float] = {}   # price a unit of each good is expected to fetch
        # T67
        self.disc: dict[str, float] = {}        # discovery price of a good that never sold
        self.disc_done: set[str] = set()        # goods that sold at least once
        self.ratio_best = 0.0                   # best realised price / cost of a sold good
        # v5 (T84)
        self.glad: dict[str, dict] = {}         # good -> ladder state (price bins, rung sizes, held main price)
        self.prev_glad: dict[str, dict[float, tuple[int, int]]] = {}  # good -> {rung price: (bin, units)} last turn
        self.glad_left: dict[str, int] = {}     # ladder units still unsold after last turn (part of prem_left)
        self.glad_model: dict[str, float] = {}  # the model's own price of each good this turn
        self.glad_sold: dict[str, list[tuple[int, int]]] = {}  # good -> (turn, units sold on rungs), last turns

    # ================================================================ API
    def decide(self, state: Observation, goods_config: GoodsConfig) -> Decision:
        gc_mode = self.params["gc_mode"]
        gc_held = gc_mode in ("promote", "defer", "freeze") and gc.isenabled()
        if gc_held:
            gc.disable()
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
            try:
                self.prev_elapsed = time.perf_counter() - started
                # T38 time guard on the number of offers.
                budget = float(self.params["split_budget_ms"]) / 1000.0
                if self.prev_elapsed > budget:
                    self.split_cap = max(int(self.params["split_floor"]), self.split_cap // 2)
                elif self.prev_elapsed < budget / 4.0 and self.split_cap < int(self.params["split_max"]):
                    self.split_cap = min(int(self.params["split_max"]), int(self.split_cap * 1.25) + 1)
            finally:
                if gc_held:
                    try:
                        if gc_mode == "promote" and hasattr(gc, "unfreeze"):
                            gc.freeze()    # O(1): every tracked object -> permanent generation, counters 0
                            gc.unfreeze()  # O(1): permanent generation -> oldest generation (still collectable)
                        elif gc_mode == "freeze" and hasattr(gc, "freeze"):
                            gc.freeze()
                        else:
                            gc.collect(0)
                    except Exception:
                        pass
                    gc.enable()

    # ============================================================== setup
    def _apply_field_size(self, state: Observation) -> None:
        """Big markets (many teams) get crowd_params; must run before _setup."""
        self.n_teams = len(state.public_capital or {})
        self.start_capital = float(state.capital)
        crowd = self.params.get("crowd_params") or {}
        if self.n_teams >= int(self.params["crowd_n"]) and crowd:
            for key, value in crowd.items():
                if key in DEFAULT_PARAMS and key not in self._explicit and key not in ("crowd_n", "crowd_params"):
                    self.bold[key] = self.params[key]
                    self.calm[key] = value
                    self.params[key] = value
            for key, value in (self.params.get("scale_params") or {}).items():
                if key in DEFAULT_PARAMS and key not in ("crowd_n", "crowd_params", "scale_params"):
                    self.bold[key] = value
                    self.calm.setdefault(key, self.params[key])
            self.mode = "calm"

    def _scale_watch(self, state: Observation) -> None:
        """V6Ema (Emanuele): big fields only, calm <-> bold on the best rivals' recent
        equity growth (cash + public stock at cost), with hysteresis."""
        if self.mode == "base" or self.start_capital <= 0:
            return
        p = self.params
        window = max(1, int(p["scale_window"]))
        if self.me is not None:
            self.cap_hist.pop(self.me, None)
        unit = {m: self.material_ref.get(m, 0.0) for m in self.raw}
        for good, options in self.recipes_for.items():
            unit[good] = min(
                (sum(unit.get(m, 0.0) * q for m, q in inputs.items()) for _, inputs in options), default=0.0
            )
        public_inv = state.public_inventories or {}
        for team, capital in (state.public_capital or {}).items():
            if team == self.me:
                continue
            stock = sum(int(q) * unit.get(g, 0.0) for g, q in (public_inv.get(team) or {}).items())
            hist = self.cap_hist.setdefault(team, [])
            hist.append(float(capital) + stock)
            if len(hist) > window + 1:
                del hist[0]
        gains = sorted(
            ((h[-1] - h[0]) / (len(h) - 1) for h in self.cap_hist.values() if len(h) >= 3),
            reverse=True,
        )
        top = gains[: max(1, int(p["scale_top"]))]
        self.growth = (sum(top) / len(top)) / self.start_capital if top else 0.0
        self.above = self.above + 1 if self.growth >= float(p["scale_on"]) else 0
        if self.mode == "calm" and self.above >= int(p["scale_persist"]):
            self.mode = "bold"
            self.params.update(self.bold)
            self.mode_log.append((int(state.turn), "bold"))
        elif self.mode == "bold" and self.growth < float(p["scale_off"]):
            self.mode = "calm"
            self.params.update(self.calm)
            self.mode_log.append((int(state.turn), "calm"))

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
        p = self.params
        self.peak_cash = self.start_capital
        self.kappa = kappa_for(self.n_teams, float(p["c_kappa"]))
        self._ready = True

    def _recognise(self, state: Observation, goods_config: GoodsConfig) -> None:
        """v3: is this the official default scenario?  Then play it with its published numbers."""
        p = self.params
        if p["horizon_on"]:
            for capital, turns in (p.get("horizon_table") or {}).items():
                if abs(self.start_capital - float(capital)) <= 1e-6 * max(1.0, float(capital)):
                    self.horizon = int(turns)
        if p.get("profile_on"):
            for capital, over in (p.get("profile_table") or {}).items():
                if abs(self.start_capital - float(capital)) <= 1e-6 * max(1.0, float(capital)):
                    for key, value in (over or {}).items():
                        if key in DEFAULT_PARAMS and key not in self._explicit and key != "profile_table":
                            p[key] = value
        if p["open_on"]:
            # T67 lever 1: set here; the engine (if recognised below) sets km_mu0 itself.
            for bidder in self.bidders.values():
                bidder.mu = float(p["open_mu"])
        try:
            if not p["expert_on"] or self.n_teams > int(p["expert_max_teams"]):
                return
            if not matches_default(goods_config, state.auction_lots, int(state.turn)):
                return
            rungs = sorted({int(x) for x in (p.get("km_ladder") or []) if int(x) > 0})
            if rungs:
                # T100: the official default market's plausible lengths, shortest first
                self._km_rungs = rungs
                self.horizon = rungs[0]
                while int(state.turn) > self.horizon and any(r > self.horizon for r in rungs):
                    self.horizon = min(r for r in rungs if r > self.horizon)
            self.expert = KnownMarket(self.horizon or DEFAULT_TURNS, p)
            for bidder in self.bidders.values():
                bidder.mu = float(p["km_mu0"])
            self._generic_budget = p["budget_frac"]
            p["budget_frac"] = float(p["km_budget_frac"])
        except Exception:
            self.expert = None
            self.expert_error = traceback.format_exc()

    def _expert_off(self) -> None:
        self.expert = None
        if hasattr(self, "_generic_budget"):
            self.params["budget_frac"] = self._generic_budget

    # ========================================================== main turn
    def _decide(self, state: Observation, goods_config: GoodsConfig) -> Decision:
        if not self._ready:
            self._apply_field_size(state)
            self._setup(goods_config)
            self._recognise(state, goods_config)
        p = self.params
        turn = int(state.turn)
        rungs = getattr(self, "_km_rungs", None)
        if rungs and self.horizon is not None:
            # T100: the game outlived a rung: the next plausible length is the known one
            while turn > self.horizon and any(r > self.horizon for r in rungs):
                self.horizon = min(r for r in rungs if r > self.horizon)
        inventory = {g: int(q) for g, q in state.inventory.items()}
        lots = {lot.good: lot for lot in state.auction_lots}
        for good, lot in lots.items():
            if lot.reserve_price > 0:
                self.material_ref[good] = float(lot.reserve_price)

        self._identify(state)
        if self.expert is None:
            self._scale_watch(state)
        self._market(state)
        self._rivals(state)
        self._ingest(state, inventory)
        was_live = self.cap_live
        if self.cap_estimate is not None and self.n_live > 0:
            # Rivals' sellable stock in turns of their capacity: small where customers outnumber what
            # the teams can make (everything sells, price decides), large where stock piles up and
            # the number of offers decides (the general rules handle that).
            ratio = sum(self.live_units.values()) / float(max(int(self.cap_estimate), 1) * self.n_live)
            self.tight = ratio if self.tight is None else 0.8 * self.tight + 0.2 * ratio
            if self.tight_on and self.tight >= float(p["cap4_loose"]) and self._slide() >= float(p["cap4_fail"]):
                # Rivals sit on many turns of stock AND our own price cuts do not move ours: the
                # number of offers decides here, not the price.  Back to the general rules, at the
                # prices held before the slide.
                self.tight_on = False
                for good, st in self.lad.items():
                    st["b"] *= math.exp(st.get("slide", 0.0))
                    st["slide"] = 0.0
                    self.prices[good] = st["b"]
            elif not self.tight_on and self.tight <= float(p["cap4_tight"]):
                self.tight_on = True
        self.cap_live = bool(
            p["cap4_on"] and self.expert is None and self.cap_estimate is not None and self.mode != "calm"
            and int(self.cap_estimate) <= int(p["cap4_max"]) and self.tight_on
            and turn - self.cap_turn <= int(p["cap4_memory"])
        )
        if was_live and not self.cap_live:
            self.lad_prev = {}

        # ---- unit-cost estimates: what we expect to pay (bid, capped by last
        # turn's shadow-value cap) and the market floor (reserve price).
        unit_price: dict[str, float] = {}
        unit_floor: dict[str, float] = {}
        for material in self.raw:
            lot = lots.get(material)
            if lot is not None:
                reserve_now = float(lot.reserve_price)
                if p["sr_on"] and self.expert is None and reserve_now > 0.0:
                    ref = self.res_ref.get(material, 0.0)
                    if (ref > 0.0 and reserve_now <= float(p["sr_ratio"]) * ref and turn >= int(p["sr_from"])
                            and self.sr_idle.get(material, 0) >= int(p["sr_idle"])):
                        self._surplus(material)
                    self.res_ref[material] = max(ref, reserve_now)
                quote = self.bidders[material].quote(reserve_now)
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

        split_on = self.split_live != "off"
        n_goods = max(1, len(self.finished))
        split_max = (max(1, min(self.split_cap, int(p["listings_max"]) // n_goods)) if split_on else 1)
        price: dict[str, float] | None = None
        targets: dict[str, int] = {}
        if self.expert is not None:
            try:
                if not self.expert.ok:
                    raise RuntimeError("sales do not fit the published default market")
                if p["lf_on"]:
                    # T65: the engine's horizon (depth and run-down value) is the table length only
                    # as an upper guess; the engine's own +60 blocks past it are kept.
                    if getattr(self, "_km_h0", None) is None:
                        self._km_h0 = int(self.expert.horizon)
                    while turn > self._km_h0:
                        nxt = [r for r in (getattr(self, "_km_rungs", None) or []) if r > self._km_h0]
                        if nxt:
                            self._km_h0 = min(nxt)  # T100: next rung of the default market's lengths
                        elif p["ext_on"]:
                            # T91: the game outlived the table: expect about as many turns again
                            self._km_h0 += max(60, self._km_h0)
                        else:
                            self._km_h0 += 60
                    h_end = self._km_h0
                    soft = int(p.get("km_soft", 0) or 0)
                    later = [r for r in (getattr(self, "_km_rungs", None) or []) if r > h_end]
                    if later and h_end != self._km_rungs[0]:
                        soft = int(p.get("km_soft_mid", 0) or 0)  # a middle rung (120 before 240)
                    if soft > 0 and later and h_end - turn + 1 > soft:
                        # T100 km_soft: the first rung acts only in its last km_soft turns
                        h_end = min(later)
                    soft_last = int(p.get("km_soft_last", 0) or 0)
                    if (soft_last > 0 and not later and getattr(self, "_km_rungs", None)
                            and h_end == self._km_rungs[-1] and h_end - turn + 1 > soft_last):
                        # the last rung too: before its last km_soft_last turns, plan for ext_on's next block
                        h_end = h_end + max(60, h_end)
                    self.expert.horizon = min(h_end, turn + self._guess(turn) - 1)
                price, targets = self.expert.plan(
                    turn, inventory, cost, max(float(state.capital), 0.0),
                    state.public_inventories, state.public_capital, self.me,
                )
                price = {g: v for g, v in price.items() if g in recipe_of or inventory.get(g, 0) > 0}
                targets = {g: v for g, v in targets.items() if g in recipe_of}
            except Exception:
                self.expert_error = traceback.format_exc()
                self._expert_off()
                price = None
        if price is None and self.cap_live:
            price, targets = self._plan_capped(turn, inventory, recipe_of, cost, floor_cost)
        elif price is None:
            price, targets = self._plan_generic(
                state, turn, inventory, recipe_of, cost, floor_cost, unit_price, split_on, split_max
            )
        worth = dict(price)  # what a unit of each good is expected to sell for
        if self.cap_live:
            worth.update(self.lad_value)
        build: dict[str, int] = {}
        self.prev_target = dict(targets)
        for good, target in targets.items():
            # units standing on the high-price shelf are not part of the target for the main shelf
            hold = (min(inventory.get(good, 0), max(0, self.prem_left.get(good, 0) - self.glad_left.get(good, 0)))
                    if self.expert is None else 0)
            build[good] = max(0, target - inventory.get(good, 0) + hold)

        # ---- priority: profit per unit, penalised by contested materials
        def priority(good: str) -> float:
            _, inputs = recipe_of[good]
            pressure = sum(q * self.bidders[m].short for m, q in inputs.items() if m in self.bidders)
            return (worth[good] - cost[good]) / (1.0 + pressure)

        order = sorted(build, key=priority, reverse=True)
        first: dict[str, int] = {}
        if p["explore_first"] and self.expert is None and not self.cap_live:
            small = int(p["probe_stock"]) + 1
            if self.cap_estimate is not None:
                small = max(small, int(float(p["explore_share"]) * self.cap_estimate))
            for good in order:
                model = self.models[good]
                sold_out = model.last_sellout(turn)
                found = self.ceiling.get(good)
                if found is not None and turn - found[1] <= int(p["explore_memory"]):
                    continue  # its ceiling is known: it competes on margin like the others
                if not model.has_recent_sale(turn):
                    first[good] = min(build[good], int(p["probe_stock"]))
                elif 0 < sold_out <= small:
                    first[good] = min(build[good], small)

        # ---- material needs (respecting an inferred production cap, +1 probe)
        remaining_cap = math.inf if self.cap_estimate is None else self.cap_estimate + (0 if self.cap_live else 1)
        need: dict[str, int] = {m: 0 for m in self.raw}
        # S3 lot feasibility: held + this turn's lots bound what can be built, so
        # we never buy parts of a kit whose other parts are not on offer.
        avail = {
            m: inventory.get(m, 0) + (int(lots[m].quantity) if m in lots else 0) for m in self.raw
        }
        plan = [(g, first[g]) for g in order if first.get(g, 0) > 0]
        plan += [(g, build[g] - first.get(g, 0)) for g in order]
        made: dict[str, int] = {g: 0 for g in build}
        for good, wanted in plan:
            quantity = int(min(max(wanted, 0), remaining_cap))
            if p["lot_feasible"]:
                inputs = recipe_of[good][1]
                feasible = min((avail.get(m, 0) // q for m, q in inputs.items()), default=0)
                quantity = max(0, min(quantity, int(feasible)))
                for m, q in inputs.items():
                    avail[m] = avail.get(m, 0) - q * quantity
            made[good] += quantity
            remaining_cap -= quantity
            for material, q in recipe_of[good][1].items():
                need[material] = need.get(material, 0) + q * quantity
        if p["lot_feasible"]:
            for good in build:
                build[good] = made[good]
        order = [g for g in order if first.get(g, 0) > 0] + [g for g in order if first.get(g, 0) <= 0]

        # ---- what one unit of each material is worth to each planned build (v3: bid ladder)
        # Proven goods (sold lately, or priced by the known-market engine): value_kappa of the
        # product price net of its other inputs.  Unproven goods: the v2 cap (reserve plus a share
        # of the margin at the guessed price), except a few scout kits that may pay much more so
        # that a good locked behind a scarce material gets tested at all.
        capital = max(float(state.capital), 0.0)
        shadow: dict[str, float] = {}
        rungs: dict[str, list[list[float]]] = {m: [] for m in self.raw}  # material -> [cap, units]
        scarce = self.bottleneck
        for material, bidder in self.bidders.items():
            if bidder.short >= float(p["value_short"]):
                self.short_turns[material] = self.short_turns.get(material, 0) + 1
            else:
                self.short_turns[material] = 0
            if self.short_turns[material] >= int(p["cap4_persist"] if self.cap_live else p["value_persist"]):
                scarce[material] = True  # supply did not adapt: a bottleneck, for the rest of the game
        for good in order:
            units = int(build.get(good, 0))
            inputs = recipe_of[good][1]
            margin = max(worth[good] - cost[good], 0.0)
            for material, q in inputs.items():
                shadow[material] = max(shadow.get(material, 0.0), margin / q)
            if units <= 0:
                continue
            proven = self._proven(good, turn)

            for material, q in inputs.items():
                lot = lots.get(material)
                bidder = self.bidders.get(material)
                if lot is None or bidder is None:
                    continue
                reserve = float(lot.reserve_price)
                kappa = float(p["shadow_kappa"]) + float(p["kappa_short"]) * float(bidder.short)
                kappa = min(kappa, max(float(p["kappa_max"]), float(p["shadow_kappa"])))
                cap_old = reserve + kappa * margin / q
                if p["value_cap_on"] and proven and scarce.get(material, False):
                    other = sum(unit_price.get(m2, 0.0) * q2 for m2, q2 in inputs.items() if m2 != material)
                    sure = worth[good]
                    ok = None if self.cap_live else self.track_ok.get(good)
                    if ok is not None:
                        sure = min(sure, ok[0])  # the last price at which the shelf really cleared
                    kv = self.kv.get(material, float(p["cap4_kv"] if self.cap_live else p["value_kappa"]))
                    cap = max(cap_old, kv * (sure - other) / q)
                    rungs[material].append([cap, float(q * units)])
                elif p["value_cap_on"] and not proven and scarce.get(material, False):
                    scouts = min(units, int(p["scout_units"]))
                    scout_cap = min(float(p["scout_mult"]) * reserve,
                                    float(p["scout_cash"]) * capital / max(1.0, float(q * scouts)))
                    rungs[material].append([max(cap_old, scout_cap), float(q * scouts)])
                    if units > scouts:
                        rungs[material].append([cap_old, float(q * (units - scouts))])
                else:
                    rungs[material].append([cap_old, float(q * units)])
        # ---- bids: one per rung, at the learned quote or the rung's cap, whichever is lower
        bids_plan: list[tuple[str, int, float, bool]] = []
        for material, lot in lots.items():
            bidder = self.bidders.get(material)
            if bidder is None or lot.quantity <= 0:
                continue
            reserve = float(lot.reserve_price)
            ladder = sorted(rungs.get(material, []), key=lambda r: -r[0])
            if not ladder:
                continue
            # units already held serve the most valuable builds; bid for the rest
            held_m = float(inventory.get(material, 0))
            for rung in ladder:
                used = min(held_m, rung[1])
                rung[1] -= used
                held_m -= used
            ladder = [r for r in ladder if r[1] > 0.0]
            if not ladder:
                continue
            top_cap = ladder[0][0]
            if reserve > 0.0 and top_cap > reserve:
                # Never let the learned markup run past what the best use justifies
                # (it would also inflate our own cost estimates and prices).
                tick = float(p["tick_abs"]) + float(p["tick_rel"]) * reserve
                bidder.mu = min(bidder.mu, max(0.0, (top_cap - tick) / reserve - 1.0))
                self.cap_prev[material] = top_cap
            quote = bidder.quote(reserve)
            if (scarce.get(material, False) and bidder.short >= float(p["value_short"])
                    and quote >= top_cap * (1.0 - 1e-9)):
                # outbid at the cap: allow a little more of the value next turn
                self.kv[material] = min(float(p["value_kappa_max"]),
                                        self.kv.get(material, float(p["cap4_kv"] if self.cap_live else p["value_kappa"]))
                                        + float(p["value_kappa_step"]))
            room = int(lot.quantity)
            merged: dict[float, list] = {}
            for cap, units in ladder:
                if room <= 0:
                    break
                quantity = min(int(units), room)
                if quantity <= 0:
                    continue
                free = cap >= quote
                bid_price = max(min(quote, cap), reserve)
                if cap < reserve and not free:
                    bid_price = reserve  # worth less than the reserve at today's prices: floor bid
                slot = merged.setdefault(round(bid_price, 6), [0, free])
                slot[0] += quantity
                slot[1] = slot[1] or free
                room -= quantity
            for bid_price, (quantity, free) in merged.items():
                bids_plan.append((material, int(quantity), float(bid_price), bool(free)))

        guard = float(p.get("cash_guard", 0.0))
        start = getattr(self, "start_capital", 0.0)
        if guard > 0.0 and start > 0.0 and capital < (1.0 - guard) * start:
            bids_plan = []  # losing money: stop buying, keep selling what we hold
        planned = sum(q * b for _, q, b, _ in bids_plan)
        budget = float(p["budget_frac"]) * capital
        # S2 cash floor: spending is the only outflow, so this bounds final cash.
        self.peak_cash = max(self.peak_cash, capital)
        floor_cash = cash_floor(self.start_capital, self.peak_cash, self.kappa, float(p["psi"]))
        reinvest = float(p["reinvest_frac"]) * sum(self.rev_hist)
        budget = max(0.0, min(budget, max(capital - floor_cash, reinvest), 0.999 * capital))
        if p["spend_on"] and start > 0.0:
            # T65 lever 2: free spending down to spend_low x start; below that a turn may spend the
            # mean revenue of the last turns plus spend_share of cash (not a stop: v4's stop switch
            # did not bound the dip and cost up to 70 % on default, REVIEW F43 T64).
            rev_mean = sum(self.rev_hist) / float(max(1, len(self.rev_hist)))
            low = rev_mean + float(p["spend_share"]) * capital
            budget = min(budget, max(capital - float(p["spend_low"]) * start, low))
        if p["guard_on"] and start > 0.0 and self.expert is None and not self.cap_live:
            # T67 lever 4: stock that does not sell cannot be sold back; once the general rules have
            # spent (1 - guard_low) of the start capital, further stock is paid from sales only.
            rev_mean = sum(self.rev_hist) / float(max(1, len(self.rev_hist)))
            budget = min(budget, max(capital - float(p["guard_low"]) * start, float(p["guard_re"]) * rev_mean))
        if budget <= 0.0:
            bids_plan = []
        if planned > budget and planned > 0:
            scale = budget / planned
            bids_plan = [(m, int(q * scale), b, f) for m, q, b, f in bids_plan]

        if p["cheap_on"] and self.expert is None:
            bids_plan += self._cheap_bids(turn, lots, inventory, need, shadow, capital, bids_plan)

        bids: list[Bid] = []
        for bidder in self.bidders.values():
            bidder.last_qty = 0
            bidder.last_capped = 0
        bid_on = {m for m, q, b, _ in bids_plan if q > 0 and math.isfinite(b)}
        for material in self.raw:
            self.sr_idle[material] = 0 if material in bid_on else self.sr_idle.get(material, 0) + 1
        for material, quantity, bid_price, free in bids_plan:
            if quantity <= 0 or not math.isfinite(bid_price):
                continue
            bids.append(Bid(material, int(quantity), float(bid_price)))
            bidder = self.bidders[material]
            reserve = float(lots[material].reserve_price)
            if free:
                bidder.last_qty += int(quantity)
            else:
                bidder.last_capped += int(quantity)
            bidder.last_price = bidder.quote(reserve)
            bidder.last_reserve = reserve

        # ---- assembly and listings
        assembly = [
            AssemblyOrder(recipe_of[good][0], int(build[good]))
            for good in order
            if build[good] > 0
        ]
        listings: list[Listing] = []
        listed: dict[str, tuple[float, int, int]] = {}  # good -> (main price, n offers, main qty)
        split_used = False
        turns_left = self._left(turn)
        if self.cap_live:
            self.lad_prev = {}
        for good in self.finished:
            if good not in price:
                continue
            quantity = inventory.get(good, 0) + build.get(good, 0)
            if quantity <= 0:
                self.prev_prem.pop(good, None)
                self.prev_glad.pop(good, None)
                continue
            if self.cap_live and good in self.lad:
                # v4 price ladder: dear steps first, so that a short build drops the cheap units
                steps = self._ladder(good, quantity, turns_left)
                total = 0.0
                for step_price, units in steps:
                    listings.extend([Listing(good, 1, float(step_price))] * int(units))
                    total += step_price * units
                shown: dict[float, int] = {}
                for step_price, units in steps:
                    shown[float(step_price)] = shown.get(float(step_price), 0) + int(units)
                self.lad_prev[good] = shown
                self.prev_prem.pop(good, None)
                self.prev_glad.pop(good, None)
                listed[good] = (total / quantity, int(quantity), int(quantity))
                split_used = split_used or quantity > 1
                continue
            rungs_now: dict[float, int] = {}
            if (p["prem_on"] and self.expert is None and split_on and quantity >= 2 and good in recipe_of
                    and self.mode != "calm" and not getattr(self, "runout", {}).get(good, False)
                    and self.through.get(good, 0.0) >= float(p["prem_through"])
                    and (turns_left is None or turns_left > int(p["prem_end"]))):
                room = int(float(p["prem_share"]) * quantity)
                state_g = self.prem.setdefault(good, {})
                for mult in p["prem_mults"]:
                    rung = state_g.setdefault(float(mult), {"n": 1, "idle": 0, "off": None, "hits": 0})
                    if rung["off"] is not None:
                        if turn - rung["off"] < int(p["prem_retry"]):
                            break
                        rung["off"], rung["idle"], rung["n"] = None, 0, 1
                    units = min(int(rung["n"]), room)
                    if units <= 0:
                        break
                    rungs_now[float(price[good]) * float(mult)] = units
                    room -= units
                    if rung["hits"] <= 0:
                        break  # a higher rung opens only once this one has sold
            glad_now: dict[float, tuple[int, int]] = {}
            if (p["glad_on"] and not rungs_now and self.expert is None and split_on and good in recipe_of
                    and self.mode != "calm" and good in self.glad and quantity >= int(p["glad_min"])
                    and not self._glad_capped()
                    and (turns_left is None or turns_left > int(p["glad_end"]))):
                glad_now = self._glad_plan(good, turn, int(quantity), int(inventory.get(good, 0)),
                                           float(price[good]), float(cost.get(good, 0.0)),
                                           float(self.glad_model.get(good, price[good])))
                for rung_price, (_, units) in glad_now.items():
                    rungs_now[rung_price] = units
            if glad_now:
                self.prev_glad[good] = glad_now
                # ladder rungs are units already held: listed first, so a build that falls short
                # shortens the main shelf (whose count is taken from the inventory) and not a rung
                for rung_price, (_, units) in glad_now.items():
                    listings.extend([Listing(good, 1, float(rung_price))] * int(units))
            else:
                self.prev_glad.pop(good, None)
            main_quantity = quantity - sum(rungs_now.values())
            offers, mean_price, n_offers = build_listings(
                good, main_quantity, float(price[good]), self.split_live, split_max, float(p["split_tick"])
            )
            listings.extend(offers)  # main shelf first: it has first claim on the units we really hold
            if not glad_now:
                for rung_price, units in rungs_now.items():
                    listings.extend([Listing(good, 1, float(rung_price))] * int(units))
            if rungs_now and not glad_now:
                self.prev_prem[good] = rungs_now
            else:
                self.prev_prem.pop(good, None)
            listed[good] = (mean_price, n_offers, int(main_quantity))
            split_used = split_used or n_offers > 1

        # Drop-detector bookkeeping: complete kits ALREADY HELD for goods we actually
        # ordered (so a valid decision must build something, whatever the auction does).
        kits = 0
        for good in order:
            if build.get(good, 0) <= 0:
                continue
            inputs = recipe_of[good][1]
            kits += min((inventory.get(m, 0) // q for m, q in inputs.items()), default=0)
        self.prev_kits_possible = kits
        self.prev_split_used = split_used

        self.prices.update(price)
        self._remember(state, inventory, listed, [(a.recipe_name, a.quantity) for a in assembly])
        return Decision(bids=bids, assembly=assembly, listings=listings)

    def _cheap_bids(self, turn: int, lots: dict, inventory: dict[str, int], need: dict[str, int],
                    shadow: dict[str, float], capital: float, bids_plan: list) -> list:
        """T85: extra bids at about the reserve for materials whose reserve has fallen."""
        p = self.params
        a = float(p["cheap_ema"])
        ema = self.__dict__.setdefault("cheap_use", {})
        ref = self.__dict__.setdefault("cheap_ref", {})
        for m in self.raw:
            ema[m] = (1.0 - a) * ema.get(m, 0.0) + a * float(need.get(m, 0))
        out: list = []
        if turn < int(p["cheap_from"]):
            for m, lot in lots.items():
                ref[m] = max(ref.get(m, 0.0), float(lot.reserve_price))
            return out
        left = self._left(turn)
        ahead = float(left) if left is not None else float(self._guess(turn))
        k = min(float(p["cheap_turns"]), max(0.0, ahead - 2.0))
        spent = sum(q * b for _, q, b, _ in bids_plan)
        start = float(getattr(self, "start_capital", 0.0))
        low = float(p["guard_low"]) * start if (p["guard_on"] and not self.cap_live) else 0.0
        budget = float(p["cheap_frac"]) * max(0.0, capital - spent - low)
        cands = []
        for m, lot in lots.items():
            reserve = float(lot.reserve_price)
            r0 = ref.get(m, 0.0)
            ref[m] = max(r0, reserve)
            if reserve <= 0.0 or r0 <= 0.0 or reserve > float(p["cheap_ratio"]) * r0:
                continue
            if shadow.get(m, 0.0) <= reserve:
                continue  # no build pays for it at today's prices
            planned = sum(q for mm, q, _, _ in bids_plan if mm == m)
            want = int(k * ema.get(m, 0.0)) - inventory.get(m, 0) - planned
            want = min(want, int(lot.quantity) - planned)
            if want > 0:
                cands.append((reserve / r0, m, want, reserve))
        for _, m, want, reserve in sorted(cands):
            price = reserve * 1.001 + 0.01
            q = min(want, int(budget // price)) if price > 0 else 0
            if q <= 0:
                continue
            budget -= q * price
            out.append((m, int(q), float(price), False))
        return out

    def _surplus(self, material: str) -> None:
        """v7: units of this material were left over at its reserve: the scarce phase is over for now."""
        bidder = self.bidders.get(material)
        if bidder is None:
            return
        if bidder.mu > float(self.params["sr_mu"]) or bidder.fails:
            self.sr_count += 1
        bidder.mu = min(bidder.mu, float(self.params["sr_mu"]))
        bidder.fails = []

    # ===================================================== general plan
    def _plan_generic(self, state: Observation, turn: int, inventory: dict[str, int],
                      recipe_of: dict, cost: dict[str, float], floor_cost: dict[str, float],
                      unit_price: dict[str, float], split_on: bool, split_max: int) -> tuple[dict, dict]:
        """Prices and stock targets from the learned demand models (v2 logic)."""
        p = self.params
        # ---- pricing and demand forecasts
        positive = [c for c in cost.values() if c > 0]
        fallback_scale = sorted(positive)[len(positive) // 2] if positive else 10.0
        price: dict[str, float] = {}
        plan_price: dict[str, float] = {}  # v5: the model's price (stock sizing); price[] is what the shelf shows
        demand: dict[str, float] = {}
        hz_on = bool(p["hazard_on"])
        h = max(float(p["hazard_h"]), 1e-6)
        left = self._left(turn)
        inv = self._left_inv(turn)  # T65 lf_on: turns left for sizing stock (= left when off)
        hz = self._hz_inv(turn)
        long_game = inv is not None and inv >= int(p["long_turns"])
        long_branch = long_game or (left is not None and hz >= int(p["long_turns"]))
        deep_from = int(p["long_from_turn"]) if long_branch else int(p["deep_from_turn"])
        # T70: realised profit so far (stock at cost): equity above start = sales paid back the spend
        equity = float(state.capital) + sum(
            q * (cost.get(g, 0.0) if g in cost else unit_price.get(g, 0.0)) for g, q in inventory.items()
        )
        start0 = float(self.start_capital)
        paid_back = (start0 > 0.0 and equity >= (1.0 + float(p["pay_min"])) * start0
                     and any(m.has_recent_sale(turn) for m in self.models.values()))
        rich = False
        ahead = 0.0
        if left is None and p["rich_on"] and start0 > 0.0:
            if (not self.rich_latch and float(state.capital) >= float(p["rich_mult"]) * start0
                    and any(m.has_recent_sale(turn) for m in self.models.values())):
                self.rich_latch = True
            # ... and not where a small production cap is known: there the cap rules decide what is
            # built, and deeper orders only push the agent against the cap (REVIEW F45, blind12 c014)
            rich = self.rich_latch and not self._glad_capped()
        if rich:
            # v6: the end is unknown, but the cash has doubled: long-game rules (deep stock as on the
            # known-long branch) for the turns a game this old can still be expected to last.
            rich_cap = float(p["ext_rich_turns"]) if (p["ext_on"] and self.horizon is not None) else float(p["rich_turns"])
            ahead = min(rich_cap, max(float(self._guess(turn)), float(p["rich_k"]) * turn))
            if ahead * h > 1.0:
                long_branch = True
                deep_from = min(deep_from, int(p["long_from_turn"]))
                h = 1.0 / ahead
            else:  # a game this young is not expected to outlast the cautious horizon (1 / hazard_h)
                rich = False
                ahead = 0.0
        if p["pay_deep"] and long_branch and paid_back:
            deep_from = min(deep_from, turn)
        deep = (bool(p["deep_on"]) and self.mode != "calm"  # never in the cautious crowd mode
                and turn >= deep_from)
        k_turns = float(p["deep_turns"]) if deep else float(p["stock_turns"])
        span = float(inv) if inv is not None else None
        if left is not None:
            # Known end: stock is worth what the turns left can sell, and the end risk is 1 / left.
            if (p["hold_on"] and inv > int(p["hold_end"]) and self.horizon is not None
                    and int(self.horizon) >= int(p["hold_min"])):
                span = max(span, float(p["hold_turns"]))  # v7: no shrinking before the run-down window
            k_turns = min(k_turns, span)
            h = max(1.0 / span, 1e-6)
        elif p["lf_on"]:
            # T65: unknown end: never more than about the turns played so far of expected sales.
            k_turns = min(k_turns, max(float(self._guess(turn)), ahead))
        self.runout: dict[str, bool] = {}
        for good in self.finished:
            if good not in recipe_of and inventory.get(good, 0) <= 0:
                continue
            model = self._model(good, cost[good] if cost[good] > 0 else fallback_scale, turn)
            held = inventory.get(good, 0)
            # S4' run-out pricing on OVERSTOCK only (length-free): held stock above
            # stock_turns turns of expected sales is priced on an effective cost
            # below replacement cost (its materials are already paid for).
            c_eff = cost[good]
            runout = False
            if hz_on and held > 0:
                ref_price = self.prices.get(good, max(cost[good], 1.0) * 2.0)
                lam = max(self._demand(model, ref_price, min(held, split_max)), 1e-6)
                cover = lam * k_turns
                if held > cover:
                    c_eff = cost[good] * min(max(cover / held, 0.0), 1.0)
                    runout = held > 2.0 * cover
                    if left is not None and self.prev_target.get(good, 0) > held:
                        # still building towards a deeper stock: every sale is replaced at cost
                        c_eff = cost[good]
                        runout = False
            self.runout[good] = runout
            if runout:
                recent = [
                    pr for t, pr, s in zip(model.obs_turn, model.obs_price, model.obs_sold)
                    if s > 0 and turn - t <= 12
                ]
                floor = max(
                    float(p["runout_floor_mult"]) * floor_cost[good],
                    float(p["runout_sale_mult"]) * min(recent) if recent else 0.0,
                ) + 0.01
            else:
                floor = floor_cost[good] * float(p["min_markup"]) + 0.01
            anchor = self._anchor(good, turn)
            if anchor is not None and not model.obs_turn:
                chosen = max(floor, anchor)  # S5: cold start from rival sale prices
            else:
                chosen = model.choose_price(c_eff, floor, turn)
            proven = model.has_recent_sale(turn)
            if p["opt_on"] and good in recipe_of and not proven and not runout:
                # T41 optimistic value for a good we could not test: no recent sale and the last
                # time it was on the shelf it sold out (or it never was).  A stale low price would
                # make its materials look too dear and the good would never be built again.
                dry = (bool(model.obs_turn) and not model.obs_cens[-1] and model.obs_sold[-1] == 0
                       and turn - model.obs_turn[-1] <= 3)
                starved = any(
                    self.bidders[m].short >= float(p["opt_short"]) for m in recipe_of[good][1] if m in self.bidders
                )
                if not dry and (starved or self.cap_estimate is not None) and cost[good] > 0:
                    ratios = sorted(
                        self.prices[g] / cost[g] for g in self.finished
                        if g != good and g in self.prices and cost.get(g, 0.0) > 0
                        and g in self.models and self.models[g].has_recent_sale(turn)
                    )
                    ratio_opt = ratios[len(ratios) // 2] if ratios else 0.0
                    ratio_opt = min(max(ratio_opt, float(p["cold_mult"])), float(p["opt_ratio_max"]))
                    opt = cost[good] * ratio_opt
                    if model.obs_turn and model.obs_cens[-1]:
                        opt = max(opt, model.obs_price[-1] * float(p["sellout_up_factor"]))
                    chosen = max(chosen, opt)
            if p["track_on"] and good in recipe_of and not runout:
                sold_l = self.last_sold.get(good, 0)
                offered = max(0, held - self.prem_left.get(good, 0)) + sold_l  # main-shelf units last turn
                last_p = float(self.prices.get(good, 0.0))
                engaged = self.track_eng.get(good, False)
                memory = int(p["track_memory"])
                ok = self.track_ok.get(good)      # last price at which most of the shelf sold
                fail = self.track_fail.get(good)  # last price at which it did not
                if ok is not None and turn - ok[1] > memory:
                    self.track_ok.pop(good, None)
                    ok = None
                if fail is not None and turn - fail[1] > memory:
                    self.track_fail.pop(good, None)
                    fail = None
                ct = 0.0
                if offered > 0 and last_p > 0.0:
                    through = sold_l / float(offered)
                    self.through[good] = 0.7 * self.through.get(good, through) + 0.3 * through
                    if through >= float(p["track_hi"]):
                        self.track_ok[good] = (last_p, turn)
                        if fail is not None:
                            # between a price that sold and one that did not: close half the gap
                            ct = last_p + 0.5 * (fail[0] - last_p) if fail[0] > 1.02 * last_p else last_p
                        else:
                            found = self.ceiling.get(good)
                            fresh = found is not None and turn - found[1] <= int(p["explore_memory"])
                            fast = sold_l >= offered and not fresh
                            ct = last_p * (1.0 + float(p["track_fast"] if fast else p["track_up"]))
                    elif engaged:
                        if through >= float(p["track_lo"]):
                            ct = last_p
                        else:
                            self.track_fail[good] = (last_p, turn)
                            self.ceiling[good] = (last_p, turn)
                            if ok is not None and ok[0] < last_p:
                                ct = ok[0]  # straight back to the last price that sold
                            else:
                                ct = last_p * (1.0 - float(p["track_down"]))
                elif engaged:
                    ct = self.track.get(good, 0.0)  # nothing on the shelf: keep the level
                self.track[good] = ct
                self.track_eng[good] = ct > chosen
                if ct > chosen:
                    chosen = ct
            if p["disc_on"] and good in recipe_of and cost[good] > 0.0:
                chosen = self._discover(good, chosen, held, cost[good], runout)
            demand[good] = model.demand_mean(chosen)
            plan_price[good] = chosen
            if (p["glad_on"] and good in recipe_of and cost[good] > 0.0 and self.mode != "calm"
                    and not self._glad_capped()
                    and (left is None or left > int(p["glad_end"]))):
                # v5 (T84): the stock is sized at the model's price; the shelf may stand higher
                self.glad_model[good] = chosen
                chosen = self._glad_price(good, turn, chosen, c_eff)
            price[good] = chosen

        # ---- stock targets (newsvendor) and build quantities
        targets: dict[str, int] = {}
        shallow: dict[str, int] = {}
        for good in price:
            chosen = plan_price[good]
            if good not in recipe_of:
                continue
            margin = max(chosen - cost[good], 0.0)
            denom = margin + float(p["holding"]) * max(cost[good], 1e-9)
            ratio = margin / denom if denom > 0 else float(p["ratio_min"])
            ratio = min(max(ratio, float(p["ratio_min"])), float(p["ratio_max"]))
            model = self.models[good]
            # T38: offers assumed when sizing builds grow with proven sales depth
            # (>= stock_split_max; ~stock_sales_mult x recent units sold per turn), so
            # deep markets get the extra-offer stock and short / dead ones do not.
            recent_sold = [s for t, s in zip(model.obs_turn, model.obs_sold) if turn - t <= 8]
            depth = (sum(recent_sold) / 8.0) if recent_sold else 0.0
            if recent_sold and p["glad_on"]:
                # v5: units sold on the ladder's rungs are sales of this good too (the model sees the main shelf only)
                depth += sum(q for t, q in self.glad_sold.get(good, ()) if turn - t <= 8) / 8.0
            stock_max = min(split_max, max(int(p["stock_split_max"]),
                                           int(float(p["stock_sales_mult"]) * depth)))
            shallow[good] = stock_max
            if deep:
                stock_max = min(split_max, max(stock_max, int(p["deep_split_max"])))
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
            glutted = self.glut.get(good, 0.0) > float(p["glut_max"])
            if glutted:
                # Rivals already hold many turns of this good's market sales.
                target = 0
            # S3 ticket stocking: with split listings each extra unit is an extra
            # offer.  Add units while P(it sells in time)*margin beats the
            # weighted cost of it never selling.
            if (
                p["ticket_stock"] and split_on and not glutted and not self.runout.get(good, False)
                and model.has_recent_sale(turn)
            ):
                rc = cost[good]
                m = chosen - rc
                k = max(target, 1)
                lam1 = self._demand(model, chosen, 1)
                gam = model.gamma if isinstance(model, TicketExpoModel) else 0.0
                # demand(n) = demand(1) * n**gamma.  An extra unit is worth holding while
                # P(it sells before the end) * margin beats the weighted cost of it never selling,
                # i.e. while its per-turn gain exceeds g0.  The gain falls with n (gamma < 1), so
                # the last worthwhile n is found by bisection (v2 stepped one unit at a time).
                if m > 0 and k < stock_max:
                    g0 = h * float(p["ticket_rho"]) * rc / m

                    def gain_at(n: int) -> float:
                        return lam1 * ((n + 1) ** gam - n ** gam)

                    if gain_at(k) > g0:
                        if gam >= 1.0 or gain_at(stock_max - 1) > g0:
                            k = stock_max
                        else:
                            lo_k, hi_k = k, stock_max - 1  # gain(lo) > g0 >= gain(hi)
                            while hi_k - lo_k > 1:
                                mid_k = (lo_k + hi_k) // 2
                                if gain_at(mid_k) > g0:
                                    lo_k = mid_k
                                else:
                                    hi_k = mid_k
                            k = hi_k
                target = max(target, k)
            # S4' stock cap: never more than stock_turns turns of expected sales.
            if hz_on:
                n_off = min(max(target, 1), stock_max)
                cap_units = max(1, int(math.ceil(self._demand(model, chosen, n_off) * k_turns)))
                target = min(target, cap_units)
            if p["track_on"] and model.has_recent_sale(turn):
                # The model can underrate demand at a tracker price: never stock less than recent sales.
                flow = max(depth, float(sellout) * float(p["sellout_stock_mult"]))
                target = max(target, int(math.ceil(float(p["flow_mult"]) * depth)) + 1)
                if (p["cap_mode"] and self.cap_estimate is not None and not glutted
                        and self.through.get(good, 0.0) >= float(p["cap_through"])):
                    # Capacity is the limit and the market takes what we offer: build what sells
                    # (+50 %, doubling after a sell-out) instead of a deep stock of one good.
                    target = max(int(p["proven_stock"]), int(math.ceil(float(p["cap_mult"]) * flow)) + 1)
            if (p["depth_on"] and deep and not glutted and not self.runout.get(good, False)
                    and model.has_recent_sale(turn) and cost[good] > 0.0 and depth > 0.0
                    and self.through.get(good, 1.0) < float(p["depth_through"])):
                rivals = float(self.live_units.get(good, 0))
                horizon_left = span if span is not None else 1.0 / h
                if rivals > 0.0:
                    n_cur = float(max(inventory.get(good, 0), 1))
                    customers = depth * (n_cur + rivals) / n_cur
                    # Stock held to the end costs its price once; every sale until then is replaced,
                    # so it earns the margin: maximise left * margin * D * n / (n + R) - cost * n.
                    best = math.sqrt(customers * rivals * horizon_left * max(chosen - cost[good], 0.0)
                                     / (cost[good] * (1.0 + float(p["depth_hurdle"])))) - rivals
                    target = max(target, int(min(best, split_max, int(p["depth_max"]))))
            if left is not None and left <= 2:
                target = min(target, int(math.ceil(depth * left * 1.2)) + (1 if depth > 0 else 0))
            target = max(target, int(p["min_stock"]))
            targets[good] = int(target)
        # T41 house money: stock at cost <= house_base x start + house_phi x profit so far.
        phi = float(p["house_phi"])
        if deep and phi > 0.0 and targets:
            equity = float(state.capital) + sum(
                q * (cost.get(g, 0.0) if g in cost else unit_price.get(g, 0.0)) for g, q in inventory.items()
            )
            house_base = float(p["long_house_base"]) if (left is not None and hz >= int(p["long_turns"])) else float(p["house_base"])
            allowed = house_base * self.start_capital + phi * max(0.0, equity - self.start_capital)
            if p["pay_house"] and paid_back:
                # T70: sales already paid back the spend: idle cash above pay_keep x start may go into stock
                allowed = max(allowed, equity - float(p["pay_keep"]) * self.start_capital)
            if rich:
                # v6: the winnings stay in the bank: stock may use the equity above rich_floor x start
                allowed = min(allowed, max(equity - float(p["rich_floor"]) * self.start_capital, 0.0))
            want = sum(t * cost.get(g, 0.0) for g, t in targets.items())
            if want > allowed and want > 0.0:
                scale = allowed / want
                for g, t in targets.items():
                    targets[g] = max(min(t, shallow.get(g, t)), int(t * scale))
        return price, targets

    # ------------------------------------------------------------- v5 (T84): general price ladder
    def _glad_bin(self, st: dict, price: float) -> int:
        return int(round(math.log(max(price, 1e-9) / st["g0"]) / math.log(float(self.params["glad_step"]))))

    def _glad_capped(self) -> bool:
        """A small production cap: units, not offers, are what is scarce, and every unit sells sooner
        or later, so a cheaper test rung only gives margin away.  No ladder there (Agent_Fra_20's prices)."""
        return self.cap_estimate is not None and int(self.cap_estimate) <= int(self.params["cap4_max"])

    def _glad_share(self, good: str, units: int) -> float:
        """Our share of the offers a customer of this good sees (ours / ours + live rivals' stock)."""
        rivals = float(self.live_units.get(good, 0))
        share = float(units) / max(float(units) + rivals, 1.0)
        return min(max(share, 0.0), float(self.params["glad_share_max"]))

    def _glad_price(self, good: str, turn: int, chosen: float, unit_cost: float) -> float:
        """v5 (T84): the main price of a good on the general path.

        Every listing is its own offer in the customers' choice, so units shown at several prices
        are several price tests run in the same turn.  Prices are binned on a fixed geometric grid;
        each bin keeps the listing-turns it offered and the units it sold (decayed).  Where the
        shelf is deep (less than prem_through of it sells per turn) the main price is HELD at the
        bin whose listings earn most per turn ((price - cost) x units sold per listing-turn): it
        moves to another bin only when that bin beats it by glad_z standard errors of its sales.
        The model's own price (`chosen`) then is one of the prices tested, not the shelf price.
        With no evidence, or where the shelf sells out, the price is the model's, as in Agent_Fra_20."""
        p = self.params
        st = self.glad.get(good)
        if st is None:
            st = self.glad[good] = {"g0": float(chosen), "bins": {}, "n": {}, "hits": {}, "idle": {}, "off": {},
                                    "next": {}, "hold": None, "moved": -10**6, "seen": -10**6}
        if self.through.get(good, 1.0) >= float(p["prem_through"]) or self.track_eng.get(good, False):
            st["hold"] = None  # the shelf sells out: the tracker and the high-price shelf handle it
            return chosen
        hold = st["hold"]
        if hold is not None and turn - st["seen"] > int(p["glad_stale"]):
            hold = st["hold"] = None
        main = chosen if hold is None else hold
        if turn - st["moved"] < int(p["glad_every"]):
            return main
        step = float(p["glad_step"])
        z = float(p["glad_z"])
        km = self._glad_bin(st, main)
        acc = st["bins"].get(km)
        if acc is None or acc[0] < float(p["glad_base"]) or main <= unit_cost:
            return main
        if hold is not None:
            # Rivals' units leave their shelves while ours stand: the held price is wrong.  (Judged
            # against rivals in the same turns, so a season without customers releases nothing.)
            flow = float(self.rival_flow.get(good) or 0.0)
            pace = flow / max(float(self.live_units.get(good, 0)), 1.0)
            if flow >= float(p["glad_flow"]) and (acc[1] < float(p["glad_dead"])
                                                  or acc[1] / acc[0] < float(p["glad_fall"]) * min(pace, 1.0)):
                st["hold"] = None
                return chosen
        st["seen"] = turn
        q0 = acc[1] / acc[0]
        v0 = (main - unit_cost) * q0
        share = self._glad_share(good, int(self.prev_listings.get(good, (0.0, 0, 0))[1]))
        kc = self._glad_bin(st, chosen)
        best, best_v = 0, v0
        for k, other in st["bins"].items():
            j = k - km
            if j == 0 or j > int(p["glad_up"]) or other[1] <= 0.0:
                continue
            if other[1] < float(p["glad_smin"]) and other[0] * q0 < float(p["glad_evid"]):
                continue
            price_j = main * step ** j
            if price_j <= unit_cost:
                continue
            sure = max(0.0, other[1] - z * math.sqrt(other[1])) / other[0]
            if j < 0 and sure > q0:
                # a cheaper probe also takes customers from our own main offers, and those who can
                # pay only the lower price saw few of our offers: the whole shelf there gains less
                sure = q0 + (sure - q0) * (1.0 - share)
            v = (price_j - unit_cost) * sure
            if v > best_v:
                best, best_v = j, v
        if best != 0:
            if best > 0:
                best = min(best, int(p["glad_jump"]))
            st["hold"] = chosen if km + best == kc else main * step ** best
            st["moved"] = turn
            return st["hold"]
        return main

    def _glad_plan(self, good: str, turn: int, quantity: int, held: int, main: float,
                   unit_cost: float, model_price: float) -> dict[float, tuple[int, int]]:
        """v5 (T84): the rungs around the main price: {rung price: (bin, units)}.

        A small rung at the model's own price when the shelf is held elsewhere, glad_down bins
        below the main price (to see when to step down) and up to glad_up above, each opened once
        the one below it has sold.  A rung above grows while one more listing there earns more
        than one more on the main shelf and shrinks when it earns less (marginal profit: our own
        offers already serve a share of the customers who can pay the rung's price).  Rung units
        are units already held."""
        p = self.params
        st = self.glad[good]
        step = float(p["glad_step"])
        km = self._glad_bin(st, main)
        acc = st["bins"].get(km)
        if acc is None or acc[1] < float(p["glad_live"]):
            return {}  # too few sales to learn anything from a rung: one price, as Agent_Fra_20
        q0 = acc[1] / acc[0] if acc[0] > 0.0 else 0.0
        share = self._glad_share(good, quantity)
        room = min(int(float(p["glad_total"]) * quantity), int(held))
        first = max(1, int(round(float(p["glad_share"]) * quantity)))
        small = max(1, int(round(float(p["glad_share_down"]) * quantity)))
        low = unit_cost * float(p["min_markup"])
        out: dict[float, tuple[int, int]] = {}
        taken: set[int] = {km}
        def probe(k: int) -> int:
            # glad_thin: once a cheaper rung has been judged (and the shelf stayed where it is)
            # one unit is enough to keep watching it
            other = st["bins"].get(k)
            if p["glad_thin"] and other is not None and (other[1] >= float(p["glad_smin"])
                                                         or other[0] * q0 >= float(p["glad_evid"])):
                return 1
            return small

        kc = self._glad_bin(st, model_price)
        if kc != km and room > 0 and model_price > low:
            units = min(probe(kc) if kc < km else small, room)
            out[model_price] = (kc, units)
            taken.add(kc)
            room -= units
        for j in range(1, int(p["glad_down"]) + 1):
            price_j = main / step ** j
            if room <= 0 or price_j <= low:
                break
            if km - j in taken:
                continue
            units = min(probe(km - j), room)
            out[price_j] = (km - j, units)
            taken.add(km - j)
            room -= units
        m0 = (main - unit_cost) * q0 * (1.0 - share)  # one more listing on the main shelf
        for j in range(1, int(p["glad_up"]) + 1):
            if room <= 0:
                break
            k = km + j
            if k in taken:
                continue
            off = st["off"].get(k)
            if off is not None:
                if turn - off < int(p["glad_retry"]):
                    break
                st["off"].pop(k, None)
                st["idle"][k] = 0
                st["n"][k] = first
            if st["idle"].get(k, 0) >= int(p["glad_idle"]):
                st["off"][k] = turn
                break
            size = min(int(st["n"].get(k, first)), max(first, room))
            other = st["bins"].get(k)
            if (m0 > 0.0 and other is not None and other[0] * q0 >= float(p["glad_evid"])
                    and turn >= st["next"].get(k, 0)):
                gain = (other[1] / other[0]) * ((main * step ** j - unit_cost) - share * (main - unit_cost))
                if gain > float(p["glad_hi"]) * m0:
                    size = int(size * float(p["glad_grow"])) + 1
                    st["next"][k] = turn + int(p["glad_every"])
                elif gain < float(p["glad_lo"]) * m0:
                    size = max(1, int(size * float(p["glad_shrink"])))
                    st["next"][k] = turn + int(p["glad_every"])
            st["n"][k] = size
            units = min(size, room)
            out[main * step ** j] = (k, units)
            room -= units
            if st["hits"].get(k, 0) <= 0:
                break  # a higher rung opens only once this one has sold
        return out

    def _discover(self, good: str, chosen: float, held: int, unit_cost: float, runout: bool) -> float:
        """T67 lever 2: descending price discovery for a good that never sold.  Holding stock is
        free, so a new good starts high (disc_mult x cost, or the best price/cost ratio realised by
        a good that sold) and steps down disc_down per turn it stood on the shelf unsold; the first
        sale hands it to the tracker, which climbs while the shelf sells out."""
        p = self.params
        last = float(self.prices.get(good, 0.0))
        if self.last_sold.get(good, 0) > 0:
            self.disc_done.add(good)
            if last > 0.0 and unit_cost > 0.0:
                self.ratio_best = max(self.ratio_best, last / unit_cost)
        if good in self.disc_done or runout:
            return chosen
        level = self.disc.get(good)
        if level is None:
            level = unit_cost * max(float(p["disc_mult"]), self.ratio_best)
        elif held > 0:
            level *= 1.0 - float(p["disc_down"])
        self.disc[good] = level
        return max(chosen, level)

    # ===================================================== v4: production cap
    def _plan_capped(self, turn: int, inventory: dict[str, int], recipe_of: dict,
                     cost: dict[str, float], floor_cost: dict[str, float]) -> tuple[dict, dict]:
        """Prices and builds when a production cap binds: capacity to the goods by what a unit
        really sells for, each good's shelf a price ladder steered by its sell-through."""
        p = self.params
        cap = int(self.cap_estimate)
        left = self._left(turn)
        step = float(p["cap4_step"])
        self.runout = {}
        self.prev_prem = {}
        self.prev_glad = {}
        self.glad_left = {}
        self.prem_left = {}
        price: dict[str, float] = {}
        value: dict[str, float] = {}
        for good in self.finished:
            if good not in recipe_of and inventory.get(good, 0) <= 0:
                continue
            c = cost.get(good, 0.0)
            st = self.lad.get(good)
            if st is None:
                model = self.models.get(good)
                seen = model is not None and bool(model.obs_turn)
                known = float(self.prices.get(good, 0.0)) if seen else 0.0
                base = known if known > 0.0 else max(float(p["cap4_start"]) * c, 1.0)
                st = self.lad[good] = {"b": base, "avg": base, "rate": 0.0, "n": 0, "seen": 0, "last": -10**6}
                # its ceiling is unknown while it was never offered, or sold out when last offered
                st["rising"] = (not seen) or bool(model.obs_cens[-1])
                if seen and st["rising"]:
                    st["b"] = base * math.exp(float(p["cap4_up"]))
                if seen:
                    recent = [u for t, u in zip(model.obs_turn, model.obs_sold) if turn - t <= 6]
                    if recent:
                        st["rate"] = sum(recent) / float(len(recent))
                        st["seen"] = len(recent)
                        if sum(recent) > 0:
                            st["n"] = 1
                            st["last"] = turn - 1
            st["b"] = max(st["b"], floor_cost.get(good, 0.0) * float(p["min_markup"]) + 0.01)
            if st["n"] > 0:
                if turn - st.get("shown", turn) > 3:
                    st["b"] = min(st["b"], st["avg"])  # back on the shelf after a pause: start from what it sold for
                # the cheapest step never runs far below what units really sold for
                st["b"] = max(st["b"], float(p["cap4_floor"]) * st["avg"])
            price[good] = st["b"]
            if st["n"] > 0 and not st.get("rising", False):
                value[good] = min(st["avg"], st["b"] * (1.0 + step) ** 2)
            else:
                value[good] = st["b"]  # untested, or sold out when last offered: worth at least its next price
        self.lad_value = value
        buildable = [g for g in price if g in recipe_of and cost.get(g, 0.0) > 0.0]
        cover = self._depth(self._left_inv(turn), turn)
        deep = float(p["cap4_deep"])
        star: dict[str, float] = {}
        for good in buildable:
            st = self.lad[good]
            want = st["rate"] * cover + 1.0
            if left is not None and left <= int(p["cap4_end"]):
                want = min(want, st["rate"] * left * 1.1 + (1.0 if st["seen"] == 0 else 0.0))
                deep = 1.0
            star[good] = want
        alloc = {g: 0 for g in buildable}
        slots = max(cap, 0)
        if left is None or left > int(p["cap4_end"]):
            # Discovery: a good that was never offered, or sold out when last offered, gets one unit
            # at its next (higher) price until a unit stays on the shelf; that is its ceiling.  At
            # most half of the capacity per turn, the goods longest off the shelf first.
            probes = [g for g in buildable if self.lad[g].get("rising", False) and inventory.get(g, 0) <= 0
                      and value[g] > cost[g]]
            probes.sort(key=lambda g: (self.lad[g].get("shown", -10**6), -(value[g] - cost[g])))
            if p["test_on"]:
                # T65: at most test_open units of never-sold goods on the shelf at once
                open_tests = sum(inventory.get(g, 0) for g in buildable if self.lad[g]["n"] <= 0)
                kept = []
                for good in probes:
                    if self.lad[good]["n"] <= 0:
                        if open_tests >= int(p["test_open"]):
                            continue
                        open_tests += 1
                    kept.append(good)
                probes = kept
            for good in probes[: max(1, slots // 2)]:
                alloc[good] = 1
                slots -= 1
        for _ in range(max(slots, 0)):
            best, best_v = None, 0.0
            for good in buildable:
                margin = value[good] - cost[good]
                if margin <= 0.0:
                    continue
                if p["test_on"] and self.lad[good]["n"] <= 0:
                    continue  # T65: a good that never sold gets probe units only
                have = inventory.get(good, 0) + alloc[good]
                fill = star[good] / (have + 1.0)
                if fill * deep < 1.0:
                    continue  # this shelf already holds far more than it sells
                v = margin * min(1.0, fill)
                if v > best_v:
                    best, best_v = good, v
            if best is None:
                break
            alloc[best] += 1
        targets = {g: inventory.get(g, 0) + alloc[g] for g in buildable}
        return price, targets

    def _slide(self) -> float:
        """Stock-weighted log price cut of our shelves since their last rise."""
        units = 0
        total = 0.0
        for good, rungs in self.lad_prev.items():
            st = self.lad.get(good)
            n = sum(rungs.values())
            if st is None or n <= 0:
                continue
            units += n
            total += n * float(st.get("slide", 0.0))
        return total / units if units > 0 else 0.0

    def _depth(self, left: int | None, turn: int | None = None) -> float:
        """Shelf depth in turns of sales.  Deep while many turns remain (a dear unit can wait for the
        customer who pays for it), shrinking to a turn's sales at a known end; shallow when the
        length of the game is not known."""
        p = self.params
        if left is None:
            if p["cap4_ext"] and turn is not None and self.horizon is not None and turn > int(self.horizon):
                # v10: the game has outlived the length table: expect as many turns again as played
                return min(float(p["cap4_depth"]),
                           max(float(p["cap4_depth_open"]), self._guess(turn) / float(p["cap4_runway"])))
            return float(p["cap4_depth_open"])
        return min(float(p["cap4_depth"]), max(1.0, left / float(p["cap4_runway"])))

    def _ladder(self, good: str, quantity: int, left: int | None) -> list[tuple[float, int]]:
        """Step prices (dearest first) for `quantity` units of `good`."""
        p = self.params
        base = float(self.lad[good]["b"])
        step = float(p["cap4_step"])
        if left is not None and left <= int(p["cap4_end"]):
            step *= max(left - 1, 0) / float(p["cap4_end"])  # no unit may wait for a dearer customer at the end
        rungs = max(1, int(p["cap4_rungs"]))
        width = max(1, int(math.ceil(quantity / float(rungs))))
        out: list[tuple[float, int]] = []
        remaining = int(quantity)
        index = 0
        while remaining > 0:
            units = min(width, remaining)
            out.append((base * (1.0 + step) ** index, units))
            remaining -= units
            index += 1
        out.reverse()
        return out

    def _ladder_feedback(self, turn: int, inventory: dict[str, int], sold_at: dict) -> None:
        """Steer each good's price so that the share of its shelf sold per turn is 1 / depth: up in
        proportion to the excess (a complete sell-out moves it by cap4_up), down in proportion to
        the shortfall (a turn without a sale by cap4_down)."""
        p = self.params
        left = self._left(turn)
        target = min(max(1.0 / self._depth(self._left_inv(turn), turn), 0.01), 0.99)
        a = float(p["cap4_ema"])
        down = float(p["cap4_down"])
        if left is not None and left <= int(p["cap4_end"]):
            down = max(down, 1.0 / max(left, 1))  # the last turns: what is left must go
        for good, rungs in self.lad_prev.items():
            st = self.lad.get(good)
            if st is None:
                continue
            sold = 0
            revenue = 0.0
            failed = math.inf  # cheapest step that kept a unit
            for rung_price, units in rungs.items():
                got = min(int(units), sold_at.get((good, round(float(rung_price), 4)), 0))
                sold += got
                revenue += got * rung_price
                if got < int(units):
                    failed = min(failed, float(rung_price))
            offered = min(sum(rungs.values()), inventory.get(good, 0) + sold)
            if offered <= 0:
                continue
            share = sold / float(offered)
            if share >= target:
                move = float(p["cap4_up"]) * (share - target) / (1.0 - target)
            elif p["test_on"] and st["n"] <= 0:
                move = -max(down, float(p["test_down"])) * (target - share) / target  # T65: never sold yet
            else:
                move = -down * (target - share) / target
            st["b"] *= math.exp(move)
            if sold < offered and math.isfinite(failed):
                st["fail"] = (failed, turn)  # a price that did not sell: the ceiling, for a while
            fail = st.get("fail")
            if fail is not None and turn - fail[1] > int(p["cap4_ceiling"]):
                fail = st["fail"] = None
            # still climbing: sold out, and the next price is below any price known to fail
            st["rising"] = sold >= offered and (fail is None or st["b"] < 0.98 * fail[0])
            if move >= 0.0 or (left is not None and left <= int(p["cap4_end"])):
                st["slide"] = 0.0
            else:
                st["slide"] = st.get("slide", 0.0) - move
            st["shown"] = turn
            if sold > 0:
                paid = revenue / sold
                st["avg"] = paid if st["n"] == 0 else (1.0 - a) * st["avg"] + a * paid
                st["n"] += 1
                st["last"] = turn
            elif st["n"] > 0:
                st["avg"] *= float(p["cap4_fade"])  # on the shelf and not sold: what a unit fetches is drifting down
            pace = sold * (1.5 if sold >= offered else 1.0)
            st["rate"] = pace if st["seen"] == 0 else (1.0 - a) * st["rate"] + a * pace
            st["seen"] += 1

    # ===================================================== helpers (Fra_1)
    @staticmethod
    def _demand(model: DemandModel, price: float, n: int) -> float:
        if isinstance(model, TicketExpoModel):
            return model.demand_mean(price, n)
        return model.demand_mean(price)

    def _anchor(self, good: str, turn: int) -> float | None:
        """observe_all only: a quantile of rivals' recent sale prices for `good`."""
        if not self.params["anchor_on"]:
            return None
        recent = [pr for t, pr in self.rival_prices.get(good, []) if turn - t <= 8]
        if len(recent) < 3:
            return None
        recent.sort()
        index = int(float(self.params["anchor_quantile"]) * (len(recent) - 1))
        return recent[index]

    # ===================================================== demand models
    def _model(self, good: str, scale: float, turn: int) -> DemandModel:
        model = self.models.get(good)
        if model is None:
            if self.params["demand_model"] != "expo":
                cls = DemandModel
            elif self.params["demand_model_fra"] == "ticket":
                cls = TicketExpoModel
            else:
                cls = ExpoDemandModel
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

    def _rivals(self, state: Observation) -> None:
        """v3: units of each finished good held by rivals whose cash has grown lately.  Stock of a
        seller that earns nothing (unsold piles of the baselines) is not a live offer."""
        live: set[str] = set()
        for team, capital in (state.public_capital or {}).items():
            if team == self.me:
                continue
            hist = self.riv_cap.setdefault(team, [])
            hist.append(float(capital))
            if len(hist) > 9:
                del hist[0]
            if len(hist) >= 4 and hist[-1] > hist[0] + 1e-6:
                live.add(team)
        units: dict[str, int] = {}
        turn = int(state.turn)
        for team, inv in (state.public_inventories or {}).items():
            if team == self.me:
                continue
            before = self.riv_prev.get(team)
            drops = self.riv_drop.setdefault(team, {})
            for good in self.finished:
                now = int(inv.get(good, 0))
                if before is not None and now < before.get(good, 0):
                    drops[good] = turn  # units left this shelf: it sells
                # live offers: the seller earns and this good moved off its shelf lately
                if team in live and turn - drops.get(good, -10**6) <= int(self.params["depth_drop_memory"]):
                    units[good] = units.get(good, 0) + now
            self.riv_prev[team] = {good: int(inv.get(good, 0)) for good in self.finished}
        self.live_units = units
        self.n_live = len(live)

    def _proven(self, good: str, turn: int) -> bool:
        """Is the current price of `good` backed by sales (or by the known market)?"""
        if self.expert is not None:
            return True
        if self.cap_live and good in self.lad:
            st = self.lad[good]
            return st["n"] > 0 and turn - st["last"] <= 12
        model = self.models.get(good)
        return model is not None and model.has_recent_sale(turn)

    def _left(self, turn: int) -> int | None:
        """Turns still to play (this one included) when the scenario length is known."""
        if self.horizon is None or turn > self.horizon:
            return None
        return self.horizon - turn + 1

    def _guess(self, turn: int) -> int:
        """T65 lf_on: turns still expected (this one included) without trusting any table: about as
        many again as played so far, at least lf_min."""
        p = self.params
        return max(int(p["lf_min"]), int(math.ceil(float(p["lf_k"]) * turn)))

    def _left_inv(self, turn: int) -> int | None:
        """Turns left used to size investment.  lf_on: the table length is an upper guess only."""
        left = self._left(turn)
        if left is None or not self.params["lf_on"] or not self.params["lf_wide"]:
            return left  # 11b: only the expert horizon and past-the-table stock use the guess
        return min(left, self._guess(turn))

    def _hz_inv(self, turn: int) -> int | None:
        """Scenario length used to size investment (the table's, or turn + _left_inv - 1)."""
        if self.horizon is None or not self.params["lf_on"]:
            return self.horizon
        inv = self._left_inv(turn)
        return self.horizon if inv is None else turn + inv - 1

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
        sold_at: dict[tuple[str, float], int] = {}
        revenue = 0.0
        for sale in new_sales:
            if self._mine(sale.seller, sellers):
                sold[sale.good] = sold.get(sale.good, 0) + int(sale.quantity)
                key = (sale.good, round(float(sale.price), 4))
                sold_at[key] = sold_at.get(key, 0) + int(sale.quantity)
                revenue += float(sale.price) * int(sale.quantity)
            elif self.me is not None and sale.price > 0:
                # observe_all: rivals' sale prices (S5 anchors), last 8 turns.
                buf = self.rival_prices.setdefault(sale.good, [])
                buf.append((int(self.prev_turn), float(sale.price)))
                if len(buf) > 200:
                    del buf[:-200]
        self.rev_hist.append(revenue)
        keep = max(1, int(self.params["reinvest_turns"]))
        if len(self.rev_hist) > keep:
            del self.rev_hist[:-keep]
        # High-price shelf: what each rung sold; the rest of a good's sales is the main shelf.
        main_sold = dict(sold)
        prem_left: dict[str, int] = {}
        for good, rungs_prev in self.prev_prem.items():
            state_g = self.prem.get(good, {})
            for mult, rung in state_g.items():
                rung["seen"] = False
            for rung_price, offered_r in rungs_prev.items():
                got = min(int(offered_r), sold_at.get((good, round(float(rung_price), 4)), 0))
                main_sold[good] = max(0, main_sold.get(good, 0) - got)
                prem_left[good] = prem_left.get(good, 0) + int(offered_r) - got
                base_price = self.prices.get(good, 0.0)
                for mult, rung in state_g.items():
                    if base_price > 0.0 and abs(base_price * mult - rung_price) <= 1e-6 * max(1.0, rung_price):
                        if got >= offered_r:
                            rung["n"] = min(int(self.params["prem_max"]), max(rung["n"] + 1, int(rung["n"] * 1.5)))
                            rung["idle"] = 0
                            rung["hits"] = rung.get("hits", 0) + 1
                        elif got > 0:
                            rung["idle"] = 0
                            rung["hits"] = rung.get("hits", 0) + 1
                        else:
                            rung["idle"] += 1
                            if rung["n"] > 1 and rung["idle"] % 3 == 0:
                                rung["n"] -= 1
                            if rung["idle"] >= int(self.params["prem_idle"]):
                                rung["off"] = int(state.turn)
                        break
        glad_left: dict[str, int] = {}
        rung_sold: dict[str, int] = {}
        glad_ok = bool(self.params["glad_on"]) and not (self.prev_maybe_dropped and not sold)
        if glad_ok:
            ema = float(self.params["glad_ema"])
            for st in self.glad.values():
                faded = []
                for k, acc in st["bins"].items():
                    acc[0] *= ema
                    acc[1] *= ema
                    if acc[0] < 0.05:
                        faded.append(k)
                for k in faded:
                    del st["bins"][k]
        for good, rungs_prev in self.prev_glad.items():
            st = self.glad.get(good)
            for rung_price, (k, offered_r) in rungs_prev.items():
                got = min(int(offered_r), sold_at.get((good, round(float(rung_price), 4)), 0))
                main_sold[good] = max(0, main_sold.get(good, 0) - got)
                prem_left[good] = prem_left.get(good, 0) + int(offered_r) - got
                glad_left[good] = glad_left.get(good, 0) + int(offered_r) - got
                if got > 0:
                    rung_sold[good] = rung_sold.get(good, 0) + got
                if st is None or not glad_ok:
                    continue
                acc = st["bins"].setdefault(k, [0.0, 0.0])
                acc[0] += float(offered_r)
                acc[1] += float(got)
                if got > 0:
                    st["hits"][k] = st["hits"].get(k, 0) + 1
                    st["idle"][k] = 0
                else:
                    st["idle"][k] = st["idle"].get(k, 0) + 1
        for good, got in rung_sold.items():
            buf = self.glad_sold.setdefault(good, [])
            buf.append((int(self.prev_turn), int(got)))
            if len(buf) > 12:
                del buf[:-12]
        self.glad_left = {g: min(q, inventory.get(g, 0)) for g, q in glad_left.items() if q > 0}
        self.prem_left = {g: min(q, inventory.get(g, 0)) for g, q in prem_left.items() if q > 0}
        self.last_sold = main_sold
        if self.lad_prev and not (self.prev_maybe_dropped and not sold):
            self._ladder_feedback(int(state.turn), inventory, sold_at)
        won: dict[str, int] = {}
        rival_best: dict[str, float] = {}
        rival_low: dict[str, float] = {}
        for result in new_auctions:
            if self._mine(result.buyer, buyers):
                won[result.good] = won.get(result.good, 0) + int(result.quantity)
                if result.price > 0:
                    self.material_ref[result.good] = float(result.price)
            elif self.me is not None:
                rival_best[result.good] = max(rival_best.get(result.good, 0.0), float(result.price))
                rival_low[result.good] = min(rival_low.get(result.good, math.inf), float(result.price))

        # A decision that ran too long may have been replaced by an empty one;
        # its outcome says nothing about prices or bids, so skip learning.
        if self.prev_maybe_dropped and not sold and not won:
            for bidder in self.bidders.values():
                bidder.last_qty = 0
                bidder.last_capped = 0
            return

        for material, bidder in self.bidders.items():
            # 11b: v4 bidding (no shading) on a material that is a bottleneck or that we were short of lately
            bidder.no_shade = (not self.params["shade_scarce"]) and (
                bool(self.bottleneck.get(material, False)) or float(bidder.short) >= float(self.params["value_short"]))
            sh_on = bool(self.params["shade_on"]) and not bidder.no_shade
            capped = int(getattr(bidder, "last_capped", 0))
            if bidder.last_qty <= 0 and capped > 0 and won.get(material, 0) >= capped:
                # every bid sat at a value cap below our quote and all were filled: the market is cheaper
                shade = float(self.params["shade_mult"] if sh_on else self.params["down_mult"])
                bidder.mu = max(0.0, bidder.mu * shade - float(self.params["down_abs"]))
            if sh_on:
                bidder.update(int(state.turn), won.get(material, 0), rival_best.get(material), rival_low.get(material))
            else:
                bidder.update(int(state.turn), won.get(material, 0), rival_best.get(material))

        # Demand observations: (mean listed price, number of offers, units sold).
        for good, entry in self.prev_listings.items():
            listed_price, n_offers, listed_qty = entry
            units = main_sold.get(good, 0)
            offered = min(listed_qty, max(0, inventory.get(good, 0) - self.prem_left.get(good, 0)) + units)
            if offered <= 0:
                continue
            st_g = self.glad.get(good)
            if st_g is not None and self.params["glad_on"] and listed_price > 0.0:
                acc = st_g["bins"].setdefault(self._glad_bin(st_g, listed_price), [0.0, 0.0])
                acc[0] += float(min(n_offers, offered))
                acc[1] += float(units)
            if self.expert is not None:
                self.expert.observe(int(self.prev_turn), good, listed_price, min(n_offers, offered), units)
            model = self.models.get(good)
            if isinstance(model, TicketExpoModel):
                model.add(self.prev_turn, listed_price, units, censored=units >= offered,
                          n=min(n_offers, offered))
            elif model is not None:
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
                self.cap_turn = int(state.turn)
            elif self.cap_estimate is not None and actual >= self.cap_estimate:
                self.cap_turn = int(state.turn)
            if self.cap_estimate is not None and actual > self.cap_estimate:
                self.cap_estimate = actual
            # Long games: let a (possibly stale) cap estimate grow back slowly.
            every = int(self.params["cap_recover_every"])
            if self.cap_estimate is not None and every > 0 and int(state.turn) - self.last_cap_raise >= every:
                self.cap_estimate += 1
                self.last_cap_raise = int(state.turn)
            # S1 drop detector: we held complete kits, ordered assembly, the call
            # was fast, yet nothing was built, sold or won -> the decision was
            # probably rejected (e.g. too many listings).  Two strikes -> off.
            if (
                self.prev_split_used
                and self.prev_kits_possible > 0
                and not self.prev_maybe_dropped
                and actual == 0
                and not sold
                and not won
            ):
                self.drop_strikes += 1
                if self.drop_strikes >= int(self.params["drop_strikes_max"]):
                    self.split_live = "off"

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
        listed: dict[str, tuple[float, int, int]],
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
        listed: dict[str, tuple[float, int, int]] = {}
        for good in goods_config.finished_goods:
            quantity = inventory.get(good, 0)
            chosen = self.prices.get(good)
            if quantity > 0 and chosen is not None and math.isfinite(chosen) and chosen > 0:
                listings.append(Listing(good, int(quantity), float(chosen)))  # single listing
                listed[good] = (float(chosen), 1, int(quantity))
        self.prev_split_used = False
        for bidder in self.bidders.values():
            bidder.last_qty = 0
        self._remember(state, inventory, listed, [])
        return Decision(bids=[], assembly=[], listings=listings)
