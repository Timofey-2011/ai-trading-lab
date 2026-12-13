from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class ExecutionCosts:
    fee_bps: int
    spread_bps: int = 0
    slippage_bps: int = 0

    @classmethod
    def from_setup(cls, setup):
        return cls(setup["fee_bps"], setup.get("spread_bps", 0), setup.get("slippage_bps", 0))

    @property
    def fee_rate(self):
        return Decimal(self.fee_bps) / 10_000

    @property
    def edge(self):
        return (Decimal(self.spread_bps) / 2 + self.slippage_bps) / 10_000

    def price(self, reference: Decimal, side: str):
        return reference * (1 + self.edge if side == "buy" else 1 - self.edge)

    def return_factor(self):
        """Return relative proceeds per unit of entry cost for unrounded labels."""
        return float(self.price(1 - self.fee_rate, "sell") / self.price(1 + self.fee_rate, "buy"))
