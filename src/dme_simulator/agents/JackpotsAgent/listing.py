"""Sale listings for one good.

Customers choose among *offers* (one per Listing), each weighted exp(-beta*p)
whatever its quantity (simulation.py ~L459-469, L564-582), and README allows
splitting a good "across several listings at different prices".  Splitting
held stock into unit listings raises our weight in the choice without
lowering the price.

Modes
* "micro":  n-1 unit listings at p and one remainder listing (all at the same price since v3).
* "spread": three listings at p*(0.95, 1.0, 1.05), stock split evenly.
* "off":    one listing (identical to StrategistAgentV5Ema).
"""

from __future__ import annotations

from dme_simulator.agents import Listing


def build_listings(
    good: str, quantity: int, price: float, mode: str, split_max: int, tick: float
) -> tuple[list[Listing], float, int]:
    """Return (listings, mean listed price, number of offers)."""
    quantity = int(quantity)
    if quantity <= 0 or not price > 0.0:
        return [], float(price), 0
    if mode == "micro" and quantity > 1 and split_max > 1:
        # v3: one shared unit listing repeated n-1 times (the simulator only reads its fields), so
        # the cost of an offer is a list slot, not an object; all offers at the same price.
        n = min(quantity, int(split_max))
        out = [Listing(good, 1, float(price))] * (n - 1)
        out.append(Listing(good, quantity - (n - 1), float(price)))
        return out, float(price), n
    elif mode == "spread" and quantity > 1:
        n = min(3, quantity)
        mults = (1.0,) if n == 1 else ((0.95, 1.05) if n == 2 else (0.95, 1.0, 1.05))
        base, extra = divmod(quantity, n)
        out = [
            Listing(good, base + (1 if i < extra else 0), float(price * mults[i]))
            for i in range(n)
        ]
    else:
        out = [Listing(good, quantity, float(price))]
    total = sum(l.quantity for l in out)
    mean = sum(l.price * l.quantity for l in out) / max(total, 1)
    return out, float(mean), len(out)
