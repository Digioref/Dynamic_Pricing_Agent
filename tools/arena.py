r"""Arena: local tournaments on the official simulator.

Plays every scenario x length x seed as one match between a field of agents and reports the
hackathon's own score: each match ranks the agents by final cash (inventory is worth nothing,
ties share the average rank), and an agent's score is its mean rank over all matches.

Usage (from the repository root, with the environment active):

    python tools/arena.py                                   # 4 portal scenarios, default field, 3 seeds
    python tools/arena.py --preset robustness --seeds 5     # 14 stress variants of the default market
    python tools/arena.py --preset quick --seeds 2          # a fast smoke run (about a minute)
    python tools/arena.py --scenarios config/portal/default.yaml --turns 40,120,240   # length sweep
    python tools/arena.py --field "JackpotsAgent,StrategistAgent,Undercutter*3,Dummy,Patient,PriceWar"
    python tools/arena.py --field "Mine=path/to/MyAgent,JackpotsAgent,Dummy,Patient,PriceWar"
    python tools/arena.py --field "JackpotsAgent,Bold=JackpotsAgent@{\"value_kappa\": 0.95},Dummy"
    python tools/arena.py --save outputs/arena/run.json --curves      # raw results + capital curves
    python tools/arena.py --list                            # agent aliases and scenario presets

Field entries are separated by commas: ``[Label=]bundle[@json][*count]``.
  bundle  an alias from --list, or a path to a folder that contains agent.py
  @json   keyword arguments for the agent's constructor (JackpotsAgent accepts any key of its
          DEFAULT_PARAMS, e.g. ``JackpotsAgent@{"glad_on": false}``)
  *count  that many copies, labelled Label#1, Label#2, ...
The first entry is the focus agent: the per-scenario table reports its rank and its best rival.

Clock.  ``--clock det`` (default) makes every run reproducible bit for bit: inside a match all
``time`` functions advance by 1 microsecond per call and decide() is called directly, so no
decision is cut by the 100 ms deadline.  Agents that adapt to their own decision time (the
JackpotsAgent halves its number of listings after a slow turn) then behave as on an infinitely
fast machine.  ``--clock real`` uses the wall clock and the simulator's own deadline, like the
portal; results then vary from run to run.  Decision times are always measured on the real
clock and reported per agent.

Speed.  With thousands of one-unit listings per turn the simulator's sales loop dominates a
match.  By default it is replaced, inside the worker processes only, by an exact copy that visits
only the listings that sold (same random draws, same float operations, so the same results);
``--exact-sales`` keeps the original.  Workers run with PYTHONHASHSEED=0.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

AGENTS = ROOT / "src" / "dme_simulator" / "agents"
BUILTIN = AGENTS / "builtin_bundles"
OPPONENTS = ROOT / "opponents"

ALIASES: dict[str, tuple[Path, str]] = {
    "JackpotsAgent": (AGENTS / "JackpotsAgent", "our final submission"),
    "StrategistAgent": (OPPONENTS / "StrategistAgent", "our round-1 agent: Bayesian pricing + newsvendor stock"),
    "AlessandroAgent": (OPPONENTS / "AlessandroAgent", "sliding-window UCB pricing on a price grid"),
    "Undercutter": (OPPONENTS / "Undercutter", "hill-climbing pricer, small stock"),
    "FixedMarkup": (OPPONENTS / "FixedMarkup", "k x material cost, small stock"),
    "Hoarder": (OPPONENTS / "Hoarder", "corners the scarcest material"),
    "Flooder": (OPPONENTS / "Flooder", "deep stock at a fixed markup"),
    "Aggro": (OPPONENTS / "Aggro", "bids 4x reserve on a third of every lot"),
    "Dummy": (BUILTIN / "DummyAgent", "official baseline"),
    "Patient": (BUILTIN / "PatientAgent", "official baseline (does nothing)"),
    "PriceWar": (BUILTIN / "PriceWarAgent", "official baseline"),
}
DEFAULT_FIELD = ("JackpotsAgent,StrategistAgent,AlessandroAgent,Undercutter,FixedMarkup,Hoarder,Flooder,Aggro,"
                 "Dummy,Patient,PriceWar")

PORTAL = [f"config/portal/{name}.yaml" for name in
          ("default", "gauntlet", "portfolio_discovery", "seasonal_bottleneck")]
PRESETS: dict[str, list[str]] = {
    "portal": PORTAL,
    "official": ["config/default.yaml", "config/scaled_market.yaml"],
    "robustness": sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "config" / "robustness").glob("*.yaml")),
    "quick": ["config/default.yaml", "config/portal/default.yaml", "config/robustness/demand_low.yaml"],
}
PRESETS["all"] = PRESETS["official"] + PORTAL + PRESETS["robustness"]


# ----------------------------------------------------------------------------- field parsing
def parse_field(spec: str) -> list[dict]:
    """``[Label=]bundle[@json][*count]`` entries -> [{"label", "path", "kwargs"}]."""
    seats: list[dict] = []
    for raw in _split_top_level(spec):
        entry = raw.strip()
        if not entry:
            continue
        count = 1
        star = entry.rfind("*")
        if star > entry.rfind("}") and entry[star + 1:].strip().isdigit():
            count, entry = int(entry[star + 1:]), entry[:star]
        label, sep, rest = entry.partition("=")
        if not sep or "{" in label:
            label, rest = "", entry
        bundle, _, js = rest.partition("@")
        bundle = bundle.strip()
        kwargs = json.loads(js) if js.strip() else {}
        if bundle in ALIASES:
            path = ALIASES[bundle][0]
        else:
            path = Path(bundle)
            if not path.is_absolute():
                path = (Path.cwd() / path).resolve()
            if not (path / "agent.py").is_file():
                raise SystemExit(f"field entry {raw!r}: {bundle!r} is neither an alias (see --list) nor a bundle folder")
        label = label.strip() or (bundle if bundle in ALIASES else path.name)
        for i in range(count):
            seats.append({"label": f"{label}#{i + 1}" if count > 1 else label, "path": str(path), "kwargs": kwargs})
    labels = [s["label"] for s in seats]
    duplicates = sorted({x for x in labels if labels.count(x) > 1})
    if duplicates:
        raise SystemExit(f"duplicate labels in the field: {duplicates} (name them with Label=bundle)")
    if len(seats) < 2:
        raise SystemExit("the field needs at least two agents")
    return seats


def _split_top_level(spec: str) -> list[str]:
    """Split on commas that are not inside a JSON object."""
    parts, depth, current = [], 0, []
    for ch in spec:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(current))
            current = []
        else:
            current.append(ch)
    parts.append("".join(current))
    return parts


# ----------------------------------------------------------------------------- worker side
_REAL_TIME = {name: getattr(time, name) for name in
              ("perf_counter", "perf_counter_ns", "monotonic", "monotonic_ns", "time", "time_ns", "process_time")}
_real_clock = _REAL_TIME["perf_counter"]


class DetClock:
    """Deterministic clock: +1 us per call to any time function, restarted for every match."""

    def __init__(self) -> None:
        self.calls = 0

    def tick(self) -> float:
        self.calls += 1
        return self.calls * 1e-6

    def install(self) -> None:
        tick = self.tick
        time.perf_counter = tick
        time.monotonic = tick
        time.process_time = tick
        time.time = lambda: 1.7e9 + tick()
        time.perf_counter_ns = lambda: int(round(tick() * 1e9))
        time.monotonic_ns = lambda: int(round(tick() * 1e9))
        time.time_ns = lambda: int(round((1.7e9 + tick()) * 1e9))

    @staticmethod
    def uninstall() -> None:
        for name, fn in _REAL_TIME.items():
            setattr(time, name, fn)


def _fast_clear_sales(self, team_decisions, report) -> None:
    """Exact copy of DMESimulator._clear_sales except for one loop: per batch of customers it
    visits only the listings that sold (np.flatnonzero, ascending like the original loop) instead
    of every listing.  Same random draws and float operations in the same order, so the results
    are identical; with one-unit listings the original loop is O(customers x listings) in Python."""
    import numpy as np
    from dme_simulator.simulation import SalesPrice

    beta = self.config.consumer_market.price_sensitivity_beta
    offers = self._collect_listings(team_decisions, report)
    valuations_by_good = self._draw_customers(report)
    report.units_sold = {team_id: {} for team_id in self.team_ids}
    report.revenue = {team_id: 0.0 for team_id in self.team_ids}
    for good, valuation_list in valuations_by_good.items():
        report.sold_by_good[good] = 0
        report.revenue_by_good[good] = 0.0
        report.stockouts[good] = 0
        if not valuation_list:
            continue
        good_offers = offers[good]
        if not good_offers:
            report.stockouts[good] = len(valuation_list)
            continue
        valuations = np.asarray(valuation_list, dtype=float)
        self.np_random.shuffle(valuations)
        sellers = [team_id for team_id, _, _ in good_offers]
        prices = np.asarray([price for _, price, _ in good_offers], dtype=float)
        quantities = np.asarray([quantity for _, _, quantity in good_offers], dtype=int)
        next_customer = 0
        customer_count = valuations.size
        while next_customer < customer_count:
            available = quantities > 0
            if not available.any():
                report.stockouts[good] += customer_count - next_customer
                break
            batch_size = min(customer_count - next_customer, int(quantities[available].min()))
            batch = valuations[next_customer: next_customer + batch_size]
            eligible = (batch[:, None] >= prices) & available[None, :]
            has_candidate = eligible.any(axis=1)
            report.stockouts[good] += int((~has_candidate).sum())
            if has_candidate.any():
                utilities = np.where(eligible[has_candidate], -beta * prices, -np.inf)
                weights = np.exp(utilities - utilities.max(axis=1, keepdims=True))
                probabilities = weights / weights.sum(axis=1, keepdims=True)
                choices = (self.np_random.random((probabilities.shape[0], 1))
                           > probabilities.cumsum(axis=1)).sum(axis=1)
                units_by_offer = np.bincount(choices, minlength=len(good_offers))
                for offer_index in np.flatnonzero(units_by_offer).tolist():
                    units = int(units_by_offer[offer_index])
                    team_id = sellers[offer_index]
                    price = float(prices[offer_index])
                    revenue = price * units
                    state = self.teams_state[team_id]
                    state.capital += revenue
                    state.inventory[good] -= units
                    quantities[offer_index] -= units
                    report.units_sold[team_id][good] = report.units_sold[team_id].get(good, 0) + units
                    report.revenue[team_id] += revenue
                    report.sold_by_good[good] += units
                    report.revenue_by_good[good] += revenue
                    self.sales_transactions.append(SalesPrice(good=good, quantity=units, price=price, seller=team_id))
            next_customer += batch_size


_ORIGINAL_CLEAR = None


def _patch_simulator(fast_sales: bool, direct_decide: bool) -> None:
    global _ORIGINAL_CLEAR
    from dme_simulator import runner
    from dme_simulator.simulation import DMESimulator

    if _ORIGINAL_CLEAR is None:
        _ORIGINAL_CLEAR = DMESimulator._clear_sales
        runner._original_decide_with_timeout = runner._decide_with_timeout
    DMESimulator._clear_sales = _fast_clear_sales if fast_sales else _ORIGINAL_CLEAR
    if direct_decide:
        runner._decide_with_timeout = lambda agent, state, goods_config, timeout_ms: agent.decide(
            state=state, goods_config=goods_config)
    else:
        runner._decide_with_timeout = runner._original_decide_with_timeout


def _seat(inner, timeout_ms: float):
    """Wraps an agent: real-clock time of every decide(), exceptions counted and re-raised."""
    from dme_simulator.agents import BaseAgent

    class Seat(BaseAgent):
        def __init__(self) -> None:
            self.inner, self.max_ms, self.total_ms, self.calls, self.exceptions, self.slow = inner, 0.0, 0.0, 0, 0, 0

        def decide(self, state, goods_config):
            started = _real_clock()
            try:
                return self.inner.decide(state, goods_config)
            except Exception:
                self.exceptions += 1
                raise
            finally:
                ms = (_real_clock() - started) * 1000.0
                self.calls += 1
                self.total_ms += ms
                self.max_ms = max(self.max_ms, ms)
                self.slow += ms >= timeout_ms

    return Seat()


def official_ranks(cash: dict[str, float], bankrupt: dict[str, bool]) -> dict[str, float]:
    """Rank by final cash, highest first; ties share the average rank; bankrupt teams come last."""
    key = {team: (0 if bankrupt[team] else 1, value) for team, value in cash.items()}
    ranks = {}
    for team, k in key.items():
        better = sum(other > k for other in key.values())
        equal = sum(other == k for other in key.values())
        ranks[team] = better + (equal + 1) / 2.0
    return ranks


def run_match(job: dict) -> dict:
    """One match in a worker process."""
    from dme_simulator.agents.loader import load_agent_bundle_class
    from dme_simulator.config import load_config
    from dme_simulator.runner import run_simulation

    det = job["clock"] == "det"
    _patch_simulator(job["fast_sales"], direct_decide=det)
    config = load_config(ROOT / job["scenario"])
    config = replace(config, output=replace(config.output, render_plots=False, progress_interval_turns=0,
                                            dashboard="none"))
    if job["turns"]:
        config = replace(config, turns=int(job["turns"]))
    timeout_ms = float(config.agents.decide_timeout_ms)
    agents = {}
    for seat in job["field"]:
        agent_class = load_agent_bundle_class(seat["path"])
        agents[seat["label"]] = _seat(agent_class(**seat["kwargs"]), timeout_ms)

    clock = DetClock() if det else None
    started = _real_clock()
    if clock:
        clock.install()
    try:
        sim = run_simulation(config, agents, seed_override=job["seed"], quiet=True)
    finally:
        if clock:
            DetClock.uninstall()
    elapsed = _real_clock() - started

    cash = {team: float(state.capital) for team, state in sim.teams_state.items()}
    bankrupt = {team: bool(state.bankrupt) for team, state in sim.teams_state.items()}
    out = {
        "scenario": job["scenario"], "turns": config.turns, "seed": job["seed"],
        "start": float(config.initial_state.starting_capital), "elapsed_s": elapsed,
        "cash": cash, "bankrupt": bankrupt, "ranks": official_ranks(cash, bankrupt),
        "decide_ms": {team: {"mean": seat.total_ms / max(seat.calls, 1), "max": seat.max_ms, "slow": seat.slow}
                      for team, seat in agents.items()},
        "problems": {team: seat.exceptions + int(getattr(seat.inner, "error_count", 0) or 0)
                     for team, seat in agents.items()},
    }
    if job["curves"]:
        out["capital_curves"] = {team: [float(x) for x in series] for team, series in sim.history.capital.items()}
    return out


# ----------------------------------------------------------------------------- driver side
def cell_name(scenario: str, turns: int | None) -> str:
    stem = Path(scenario).with_suffix("").as_posix()
    stem = stem[len("config/"):] if stem.startswith("config/") else stem
    return f"{stem}@{turns}" if turns else stem


def report(results: list[dict], field: list[dict]) -> None:
    labels = [seat["label"] for seat in field]
    focus = labels[0]
    cells: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        cells[r["cell"]].append(r)

    print(f"\nPer scenario: rank of {focus} (mean over seeds), its cash / start capital, best rival")
    print(f"  {'scenario':34s} {'turns':>5s} {'seeds':>5s} {'rank':>6s} {'cash/start':>11s}   best rival (mean rank)")
    for cell, rows in cells.items():
        rank = statistics.mean(r["ranks"][focus] for r in rows)
        ratio = statistics.mean(r["cash"][focus] / r["start"] for r in rows)
        rivals = {t: statistics.mean(r["ranks"][t] for r in rows) for t in labels if t != focus}
        best = min(rivals, key=rivals.get)
        print(f"  {cell:34s} {rows[0]['turns']:5d} {len(rows):5d} {rank:6.2f} {ratio:10.2f}x   "
              f"{best} ({rivals[best]:.2f})")

    n_cells = len(cells)
    print(f"\nOverall: mean rank over {len(results)} matches ({n_cells} scenario cells); lower is better")
    print(f"  {'agent':22s} {'mean rank':>9s} {'wins':>5s} {'worst cell':>11s} {'median cash/start':>18s} "
          f"{'max ms':>7s} {'errors':>6s}")
    rows_out = []
    for team in labels:
        ranks = [r["ranks"][team] for r in results]
        per_cell = [statistics.mean(r["ranks"][team] for r in rows) for rows in cells.values()]
        ratios = [r["cash"][team] / r["start"] for r in results]
        rows_out.append((statistics.mean(ranks), team, sum(x == 1.0 for x in ranks), max(per_cell),
                         statistics.median(ratios), max(r["decide_ms"][team]["max"] for r in results),
                         sum(r["problems"][team] for r in results)))
    for mean_rank, team, wins, worst, median_ratio, max_ms, errors in sorted(rows_out):
        print(f"  {team:22s} {mean_rank:9.2f} {wins:5d} {worst:11.2f} {median_ratio:17.2f}x {max_ms:7.1f} {errors:6d}")
    slow = sum(r["decide_ms"][t]["slow"] for r in results for t in labels)
    if slow:
        print(f"\n  note: {slow} decisions took >= the deadline on the real clock "
              "(machine load counts; the portal cut such calls to an empty decision)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--preset", default=None, choices=sorted(PRESETS), help="scenario set (default: portal)")
    parser.add_argument("--scenarios", nargs="+", default=None, help="scenario YAML files (overrides --preset)")
    parser.add_argument("--turns", default="", help="comma-separated game lengths to play each scenario at")
    parser.add_argument("--seeds", type=int, default=3, help="seeds per scenario (default 3)")
    parser.add_argument("--first-seed", type=int, default=1, help="first seed (seeds are consecutive)")
    parser.add_argument("--field", default=DEFAULT_FIELD, help="agents in every match (see the module docstring)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--clock", choices=("det", "real"), default="det")
    parser.add_argument("--exact-sales", action="store_true", help="use the simulator's original sales loop")
    parser.add_argument("--save", default="", help="write every match result to this JSON file")
    parser.add_argument("--curves", action="store_true", help="with --save: include per-turn capital of every team")
    parser.add_argument("--list", action="store_true", help="list agent aliases and presets, then exit")
    args = parser.parse_args()

    if args.list:
        print("Agent aliases:")
        for name, (path, what) in ALIASES.items():
            print(f"  {name:16s} {what:58s} {path.relative_to(ROOT).as_posix()}")
        print("\nPresets:")
        for name, files in PRESETS.items():
            print(f"  {name:11s} {len(files):2d} scenarios: " + ", ".join(cell_name(f, None) for f in files))
        print(f"\nDefault field: {DEFAULT_FIELD}")
        return 0

    scenarios = args.scenarios or PRESETS[args.preset or "portal"]
    scenarios = [Path(s).resolve().relative_to(ROOT).as_posix() if Path(s).resolve().is_relative_to(ROOT)
                 else str(Path(s).resolve()) for s in scenarios]
    for s in scenarios:
        if not (ROOT / s).is_file():
            raise SystemExit(f"scenario not found: {s}")
    lengths = [int(x) for x in args.turns.split(",") if x.strip()] or [None]
    field = parse_field(args.field)
    seeds = list(range(args.first_seed, args.first_seed + args.seeds))

    jobs = []
    for scenario in scenarios:
        for turns in lengths:
            for seed in seeds:
                jobs.append({"scenario": scenario, "turns": turns, "seed": seed, "field": field,
                             "clock": args.clock, "fast_sales": not args.exact_sales,
                             "curves": bool(args.curves and args.save), "cell": cell_name(scenario, turns)})

    print(f"Arena: {len(scenarios)} scenario(s) x {len(lengths)} length(s) x {len(seeds)} seed(s) = "
          f"{len(jobs)} matches, {len(field)} agents, clock {args.clock}, "
          f"{'exact' if args.exact_sales else 'fast'} sales, {args.workers} worker(s)")
    print("Field: " + ", ".join(s["label"] + (json.dumps(s["kwargs"]) if s["kwargs"] else "") for s in field))

    from concurrent.futures import ProcessPoolExecutor, as_completed
    import multiprocessing

    os.environ["PYTHONHASHSEED"] = "0"  # inherited by the spawned workers: set iteration order is fixed
    results: list[dict] = []
    started = time.perf_counter()
    focus = field[0]["label"]
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max(1, args.workers), mp_context=context) as pool:
        futures = {pool.submit(run_match, job): job for job in jobs}
        for done, future in enumerate(as_completed(futures), 1):
            job = futures[future]
            r = future.result()
            r["cell"] = job["cell"]
            results.append(r)
            order = sorted(r["ranks"], key=r["ranks"].get)
            print(f"  [{done:3d}/{len(jobs)}] {job['cell']:34s} seed {job['seed']:<4d} {r['elapsed_s']:6.1f}s  "
                  f"{focus} rank {r['ranks'][focus]:.1f} ({r['cash'][focus] / r['start']:.2f}x start)   "
                  f"1st {order[0]}", flush=True)
    order = {(j["cell"], j["seed"]): i for i, j in enumerate(jobs)}
    results.sort(key=lambda r: order[(r["cell"], r["seed"])])
    report(results, field)
    print(f"\nDone in {time.perf_counter() - started:.0f} s.")

    if args.save:
        out = Path(args.save)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {"field": field, "clock": args.clock, "fast_sales": not args.exact_sales, "matches": results}
        out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        print(f"Saved {len(results)} matches to {out}")
    bad = sum(math.isnan(v) for r in results for v in r["cash"].values())
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
