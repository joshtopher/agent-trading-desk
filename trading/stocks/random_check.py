"""Would useless ideas get through? Run the saved strategies on prices with nothing to find.

The past days are put in random order, the same order for every stock, and every stock gets the
same average gain. So the ups and downs look real, but no pattern in them means anything. An idea
that passes here was lucky, and if many do, the tests are too loose. No Claude calls.

uv run python -m trading.stocks.random_check --shuffles 4
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from trading.core import metrics
from trading.core.gate import check_bar, check_extra_year
from trading.core.paths import Paths
from trading.core.practice import CHECK_END, PRACTICE_END, beats_luck, judge
from trading.stocks.desk import DESK
from trading.stocks.engine import backtest
from trading.stocks.engine.data import DEFAULT_SYMBOLS, load_bars, synthetic_universe
from trading.stocks.strategies.baselines import buy_and_hold

PRICES = ["open", "high", "low", "close"]


def shuffled(bars: dict[str, pd.DataFrame], seed: int) -> dict[str, pd.DataFrame]:
    """The same days in random order, with every stock's average gain made equal."""
    days = len(next(iter(bars.values())))
    order = np.random.default_rng(seed).permutation(np.arange(1, days))
    average = {s: np.log(df["close"].iloc[-1] / df["close"].iloc[0]) for s, df in bars.items()}
    middle = float(np.mean(list(average.values())))
    out = {}
    for s, df in bars.items():
        before = df["close"].shift().to_numpy()[:, None]
        level = np.exp((middle - average[s]) / (days - 1))
        moves = (df[PRICES].to_numpy() / before)[order] * level
        close = df["close"].iloc[0] * np.concatenate([[1.0], np.cumprod(moves[:, 3])])
        new = pd.DataFrame(index=df.index, columns=df.columns, dtype=float)
        new.iloc[0] = df.iloc[0]
        new.loc[new.index[1:], PRICES] = moves * close[:-1, None]
        busy = (df["volume"] / df["volume"].rolling(60, min_periods=1).median()).to_numpy()
        new["volume"] = np.concatenate([busy[:1], busy[order]]) * df["volume"].median()
        out[s] = new
    return out


def gates(source: str, bars: dict[str, pd.DataFrame], hold: pd.Series, tries: int) -> dict:
    """Which tests one strategy passes: the practice rules, the luck test, the check year and
    the exam's numbers."""
    evaluation = DESK.evaluate(source, bars)
    if not evaluation.ok:
        return {"stage": evaluation.stage}
    gains, costs, positions = backtest.gains_and_costs(evaluation.positions, bars)
    net, days = gains - costs, hold.index
    early = days[days <= PRACTICE_END]
    year = days[(days > PRACTICE_END) & (days <= CHECK_END)]
    exam = DESK.split(bars)[1]
    result = judge(net[early], (gains - 2 * costs)[early], positions.loc[early], hold[early])
    held = {s: buy_and_hold.generate_signals(df) for s, df in bars.items()}
    final = check_bar(
        DESK.backtest(evaluation.positions, bars, period=exam),
        backtest.run_backtest(held, bars, period=exam),
    )
    year_before = DESK.extra_year(bars)
    twice = check_extra_year(
        DESK.backtest(evaluation.positions, bars, period=year_before),
        backtest.run_backtest(held, bars, period=year_before),
    )
    return {
        "score": round(result.score, 3),
        "edge": round(result.edge, 2),
        "rules": result.ok,
        "luck": beats_luck(result, tries),
        "check": metrics.sharpe(net[year]) > metrics.sharpe(hold[year]),
        "exam": final.passed,
        "extra_year": twice.passed,
    }


_BARS: dict = {}


def _load(seed: int | None, synthetic: bool):
    if seed not in _BARS:
        real = synthetic_universe(n=1700) if synthetic else load_bars(DEFAULT_SYMBOLS)
        bars = real if seed is None else shuffled(real, seed)
        held = {s: buy_and_hold.generate_signals(df) for s, df in bars.items()}
        _BARS[seed] = bars, backtest.daily_returns(held, bars)[0]
    return _BARS[seed]


def _one(job) -> tuple[int | None, str, dict]:
    file, seed, tries, synthetic = job
    bars, hold = _load(seed, synthetic)
    return seed, Path(file).stem, gates(Path(file).read_text("utf-8"), bars, hold, tries)


def report(rows: list[dict]) -> str:
    ran = [r for r in rows if "score" in r]
    after = {
        "keep the practice rules": lambda r: r["rules"],
        "and beat luck": lambda r: r["rules"] and r["luck"],
        "and pass the check year": lambda r: r["rules"] and r["luck"] and r["check"],
        "and pass the exam": lambda r: r["rules"] and r["luck"] and r["check"] and r["exam"],
        "pass the final test alone": lambda r: r["exam"],
        "pass it and the extra year (today's way)": lambda r: r["exam"] and r["extra_year"],
    }
    lines = [f"{len(ran)} strategies ran"]
    lines += [f"  {sum(map(test, ran)):3} {words}" for words, test in after.items()]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--shuffles", type=int, default=4)
    parser.add_argument("--first", type=int, default=1, help="number of the first random order")
    parser.add_argument("--real", action="store_true", help="also run them on the real prices")
    parser.add_argument("--limit", type=int, default=None, help="only this many strategies")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    paths = Paths()
    folders = (paths.approved, paths.benched, paths.retired, paths.candidates)
    files = [str(f) for d in folders for f in sorted(d.glob("*.py"))][: args.limit]
    seeds = ([None] if args.real else []) + list(range(args.first, args.first + args.shuffles))
    if not args.synthetic:
        load_bars(DEFAULT_SYMBOLS)  # download once, before the workers start
    jobs = [(f, seed, len(files), args.synthetic) for seed in seeds for f in files]
    results: dict = {seed: {} for seed in seeds}
    with ProcessPoolExecutor() as workers:
        for seed, name, row in workers.map(_one, jobs):
            results[seed][name] = row
    for seed, rows in results.items():
        title = "Real prices" if seed is None else f"Random prices {seed}"
        print(f"{title}: {report(list(rows.values()))}")
    if args.out:
        named = {"real" if k is None else f"random_{k}": v for k, v in results.items()}
        args.out.write_text(json.dumps(named, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
