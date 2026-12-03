# A dynamic pricing agent 

Team **jackpots**' final agent for the AIRIC-Polimi Dynamic Pricing hackathon (November 2026), together
with the official simulator and the tools we used to test it locally.

In each game, teams bid for raw materials in a sealed auction, assemble products and sell them in one
shared market. They are scored on final cash only, and nobody is told how long the game lasts. Our agent
finished **2nd of 9 teams** on the public portal, 1st in two of the four scenarios.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/agent-turn-dark.svg">
    <img src="docs/img/agent-turn-light.svg" width="100%" alt="One turn of the agent: it looks at its cash, stock, trades, the parts on auction and its rivals; one of three pricing strategies (known market, capacity ladder, general rules) sets prices and stock targets; these become bids for parts, builds and one price tag per unit, which the market settles as auction, production and sales before the next turn.">
  </picture>
</p>
<p align="center"><em>One turn of the agent: one of three pricing strategies sets prices and stock, then the market settles.</em></p>

**[How the agent works: the illustrated explainer →](https://digioref.github.io/AIRIC_Hackaton_Dynamic_Pricing/)**
## Results

Public portal at the deadline, 30 November 2026: the last page with the final bundle live, 9 teams plus
3 baseline agents in every match.

| Scenario | Turns | Start cash | Our final cash | Multiple | Place |
|---|--:|--:|--:|--:|:-:|
| `default` | 120 | 12,000 | 75,207 | 6.3× | **1st** (2nd place: 29,339) |
| `gauntlet` | 300 | 420,000 | 8,018,409 | 19.1× | 2nd (1st place: 9,329,015) |
| `portfolio_discovery` | 300 | 40,000 | 3,249,896 | 81.2× | **1st** (2nd place: 3,183,006) |
| `seasonal_bottleneck` | 300 | 1,800,000 | 11,445,840 | 6.4× | 3rd (1st place: 15,184,154) |
| **Mean rank** | | | | | **1.75, 2nd overall** (winner 1.50) |

## The agent in one minute

The code is in [`src/dme_simulator/agents/JackpotsAgent/`](src/dme_simulator/agents/JackpotsAgent): six
files, about 3,300 lines, Python standard library and numpy only. It was uploaded to the portal as
`final_best_ema`.

- **Count listings, not units.** Customers choose among listings with weights `exp(-β·price)`, and each
  listing counts once whatever its quantity. Every held unit is therefore listed separately, so stock
  depth buys market share. Against rivals worth `R` of our listings, the profit-maximising depth is
  `n* = √(D·R·H·m/c) − R` (D buyers per turn, H turns left, margin m, unit cost c).
- **Three planners; each turn uses exactly one:**
  - **Known-market engine** (`expert.py`): for the official `default` market, recognised on turn 1, it
    uses the published customer model and fits only the rivals' weight.
  - **Capacity ladder**: when a small production cap binds, it gives capacity to the best-margin good
    and prices each shelf on a 10-step ladder.
  - **General rules**: for everything else, Bayesian log-linear demand with Thompson sampling, a
    sell-through tracker, side-by-side price tests and a small high-price shelf.
- **Bids capped by value.** Each planned use of a material places one bid, capped by what that use
  earns. The markup is learned from fills. Materials that stay scarce may be bid up to a set share of
  a finished unit's value.
- **An unknown end.** The expected remaining length grows with the turns played. A ladder of plausible
  lengths (40, 120, 240) applies to the default market, stock is held late in long games, and it runs
  down only near a known end.
- **Safe under 100 ms.** Garbage collection is held during `decide()`, slow turns trigger a time guard
  on the number of listings, and any internal error falls back to a safe decision. In a real-clock run of
  the four portal reconstructions, four matches at once on a laptop, the slowest decision took 32 ms.

Each behaviour has a named parameter in `DEFAULT_PARAMS` (agent.py). Settings specific to the four
portal scenarios are kept in two small tables keyed by their exact starting capital; any other
scenario plays the general rules.

## Repository layout

```
src/dme_simulator/              the official simulator (AIRIC-Polimi), unchanged
  agents/JackpotsAgent/         our final agent
    agent.py                    router, general rules, capacity ladder, horizon, safety
    expert.py                   known-market engine for the official default market
    demand.py                   Bayesian demand models
    bidding.py                  material bidder: markup learned from fills
    listing.py                  sale listings
    governor.py                 cash floor (off by default)
  agents/builtin_bundles/       official baselines: Dummy, Patient, PriceWar
opponents/                      sparring agents for local tournaments
  StrategistAgent/              our round-1 agent: Bayesian pricing, newsvendor stock
  AlessandroAgent/              sliding-window UCB pricing on a price grid
  Aggro/ FixedMarkup/ Flooder/ Hoarder/ Undercutter/   simple bots that stress one weakness each
config/
  default.yaml scaled_market.yaml tutorial_*.yaml      official scenarios
  portal/                       local reconstructions of the four portal scenarios (+ 2 alternates)
  robustness/                   14 variants of the default market
tools/
  arena.py                      local tournaments scored by mean rank
  validate.py                   portal-style checks and the upload ZIP
docs/
  index.html                    the agent explained (GitHub Pages)
  img/                          the README illustration (light and dark)
  simulator_guide.md            the organisers' guide to the simulator and the game rules
  agent_interface.md            the organisers' reference for the agent API
benchmarks/                     simulator benchmark (upstream)
```

## Quick start

Python 3.11 to 3.13. With [uv](https://docs.astral.sh/uv/):

```bash
uv sync --locked
uv run dme-sim --config config/default.yaml --ui none             # one 40-turn game, plain progress
uv run dme-sim --config config/portal/default.yaml --ui window    # the portal's 120-turn default, with the dashboard
```

With conda: `conda env create -f environment.yml && conda activate dme`. With pip: `pip install -e .`
in a virtual environment. Then drop the `uv run` prefix from the commands.

`dme-sim` discovers every agent bundle under `src/dme_simulator/agents/`, so `JackpotsAgent` plays
alongside the three official baselines. Add a sparring agent with
`--extra-agent opponents/StrategistAgent`. Run `dme-sim --help` for recording, replay and batch runs.

## Local tournaments: `tools/arena.py`

The arena plays a field of agents on a set of scenarios, lengths and seeds and reports the hackathon's
own score. Each match ranks agents by final cash (stock is worth nothing, ties share the average rank),
and an agent's score is its mean rank.

```bash
uv run python tools/arena.py --list                              # agent aliases and scenario presets
uv run python tools/arena.py --preset quick --seeds 2            # smoke run, about a minute
uv run python tools/arena.py --preset portal --seeds 3           # the four portal scenarios
uv run python tools/arena.py --preset robustness --seeds 5       # 14 stress variants
uv run python tools/arena.py --scenarios config/portal/default.yaml --turns 40,120,240
uv run python tools/arena.py --field "Mine=path/to/MyAgent,JackpotsAgent,Dummy,Patient,PriceWar"
uv run python tools/arena.py --field 'JackpotsAgent,NoTests=JackpotsAgent@{"glad_on": false},Dummy'
uv run python tools/arena.py --save outputs/arena/run.json --curves   # raw results and capital curves
```

- **Field syntax**: `[Label=]bundle[@json][*count]`. A bundle is an alias or a folder with an
  `agent.py`. `@json` passes constructor arguments (JackpotsAgent accepts any key of
  `DEFAULT_PARAMS`). `*count` adds copies. The first entry is the focus of the per-scenario table.
- **Reproducible by default** (`--clock det`): inside a match every clock call advances by 1 µs, so
  agents that time themselves behave identically on every run. `--clock real` uses the wall clock and
  the 100 ms deadline, like the portal. Decision times are always measured on the real clock and
  reported.
- **Fast and exact**: the simulator's sales loop is replaced, only in the worker processes, by an
  equivalent one that visits only the listings that sold. It makes the same random draws and the same
  float operations, so results are identical. `--exact-sales` keeps the original loop.
- Matches run in parallel (`--workers`). A 300-turn gauntlet takes one to three minutes; the other
  portal scenarios take from a few seconds to about a minute.

## Scenarios

| Folder | What it is |
|---|---|
| `config/default.yaml`, `scaled_market.yaml`, `tutorial_*.yaml` | The organisers' published scenarios, unchanged. |
| `config/portal/default.yaml` | The official default market played for 120 turns, as on the portal. |
| `config/portal/gauntlet.yaml`, `portfolio_discovery.yaml`, `seasonal_bottleneck.yaml` | **Reconstructions.** Only each portal scenario's name, length and starting capital were public. We fitted market parameters to the final cash of the portal's baseline agents, which play by fixed rules, so their results act as probes of the market. Each file's header lists what was fitted. |
| `config/portal/portfolio_cap3.yaml`, `seasonal_grow.yaml` | Alternative reconstructions that follow the shapes of the portal's capital curves more closely. `portfolio_cap3` tracked our own portal cash to within 1.5 % at turns 60, 120 and 150. |
| `config/robustness/` | The default market with one thing changed: fewer or more customers, valuations halved or doubled, price sensitivity ×5, scarce or expensive materials, a production cap, 15 or 60 turns, full transaction visibility, a rich start, or a different economy altogether (`alt_goods`). |

## Validating a submission

```bash
uv run python tools/validate.py                                   # JackpotsAgent
uv run python tools/validate.py --bundle opponents/StrategistAgent
```

The script applies the portal's file rules (file count, size, extensions, one `agent.py`, imports
limited to the standard library and numpy). It builds the upload ZIP in `outputs/submission/`, loads
the agent from the extracted copy, and plays the official scenarios, reporting decision latency
against the 100 ms limit.

## How we tested

The portal ran one match per scenario per tournament, so each leaderboard page was a single draw that
moved whenever any team uploaded. We decided changes offline:

- **Paired matches with seats swapped**: two candidates play in the same market, then the match is
  replayed with their seats exchanged.
- **A calibrated gate**: A/A runs measured the noise. A change shipped only if its mean-rank gain
  exceeded about two standard errors and no class of scenario got worse.
- **Held-out scenarios** from 10 to more than 1,300 turns, never tuned on.
- **A frozen rival**, because a change that stocks more also hurts its own twin in a paired match,
  which can flatter it.

How each part of the agent behaves, in plain words and with its parameters, is in the
[explainer](https://digioref.github.io/AIRIC_Hackaton_Dynamic_Pricing/).

## Team
The team is composed of:

- Francesco Di Giore [@Digioref](https://github.com/Digioref)
- Emanuele Andaloro [@EmaAnd8](https://github.com/EmaAnd8)
- Federico de Introna [@federicodeintrona](https://github.com/federicodeintrona)
- Alessandro Conti [@AlessandroConti11](https://github.com/AlessandroConti11).
