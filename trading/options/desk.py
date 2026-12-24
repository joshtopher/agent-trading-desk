"""The options desk, as the shared code sees it. `data` is an OptionsMarket, and a strategy's
positions are its on/off signal per minute for each stock."""

from __future__ import annotations

from trading.core.desk import Desk
from trading.options.engine import backtest, evaluate
from trading.options.strategies.interface import STRUCTURE_NAMES, Signals, read_settings
from trading.options.structures import STRUCTURES


class OptionsDesk(Desk):
    name = "options"
    benchmark_name = "Buying and keeping the 21 stocks"
    revisions = 2
    kinds = STRUCTURE_NAMES

    def kind_of(self, source):
        try:
            return read_settings(source)[0]
        except (SyntaxError, ValueError):
            return None  # the checks report it

    def training_report(self, positions, data):
        """Runs only the training days, so nothing here can come from the unseen ones."""
        train, unseen = self.split(data)
        early = Signals(
            {s: x.where(x.index < unseen[0], 0.0) for s, x in positions.items()},
            positions.structure,
            positions.days_to_expiry,
        )
        sim = backtest.simulate(early, data)
        return backtest.run_backtest(sim, train), backtest.describe(sim, positions.structure)

    def symbols(self, data):
        return sorted(data.minutes)

    def days(self, data):
        return data.days()

    def evaluate(self, source, data):
        return evaluate.evaluate_candidate(source, data)

    def details(self, positions):
        return {"structure": positions.structure, "days_to_expiry": positions.days_to_expiry}

    def simulate(self, positions, data) -> backtest.Simulation:
        """The backtest, run once per strategy and market. The unseen months start with fresh
        money: a strategy that lost nearly everything before them would otherwise be scored on
        what little it had left."""
        done = getattr(positions, "simulation", None)
        if done is None or done[0] is not data:
            unseen = self.split(data)[1]
            sim = backtest.simulate(positions, data, restart=unseen[0])
            done = (data, sim)
            positions.simulation = done
        return done[1]

    def daily_returns(self, positions, data):
        return self.simulate(positions, data).daily

    def backtest(self, positions, data, *, period=None):
        return backtest.run_backtest(self.simulate(positions, data), period)

    def benchmark(self, data, period):
        """Buy every stock once and keep it, no options."""
        gains = data.closes().pct_change()
        for symbol, first in data.first.items():
            gains.loc[:first, symbol] = float("nan")  # leave out stock splits, as strategies do
        daily = gains.mean(axis=1).fillna(0.0)
        return backtest.run_backtest(backtest.Simulation(daily, [], {}), period)

    def daily_positions(self, positions, data):
        """The share of each day the signal was on. The kind of position is part of the name, so
        the same signal with another kind isn't a copy."""
        kind = f"{positions.structure}:{positions.days_to_expiry}"
        day = data.index.normalize()
        return {f"{s}:{kind}": signal.groupby(day).mean() for s, signal in positions.items()}

    def holdings(self, positions, data, dollars):
        """The positions the backtest still has open."""
        out = []
        for t in self.simulate(positions, data).trades:
            if not t.still_open:
                continue
            legs = STRUCTURES[positions.structure].legs
            out.append(
                {
                    "symbol": t.symbol,
                    "kind": positions.structure,
                    "since": t.opened.strftime("%Y-%m-%d"),
                    "expiry": t.contracts[0].expiry,
                    "legs": [
                        {
                            "side": "buy" if leg.side > 0 else "sell",
                            "type": c.kind,
                            "strike": c.strike,
                        }
                        for leg, c in zip(legs, t.contracts, strict=True)
                    ],
                }
            )
        return out


DESK = OptionsDesk()
