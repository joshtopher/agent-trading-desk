"""Invent and test Big bets strategies, on GitHub Actions.

uv run python -m trading.options.bigbets.lab --ai-rounds 6
uv run python -m trading.options.bigbets.lab --synthetic --files FOLDER

Each idea is written by the strategist, improved twice on the training months, and tested once on
the last 6 months. Every idea is saved with its honest numbers, passed or not. It never sends
orders: live.py does that.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from trading.core.paths import Paths, append_jsonl, read_jsonl
from trading.options.bigbets import engine
from trading.options.bigbets.days import evaluate
from trading.options.bigbets.prices import BetPrices
from trading.options.bigbets.strategies.interface import read_settings

STRATEGIES = Path("trading/options/bigbets/strategies")
REVISIONS = 2
LATE_STARTS = (12, 14)  # also try betting at these hours, in case GitHub starts the run late


def training_notes(report: dict, settings, skipped: dict) -> str:
    """What the strategist is told between versions. Training months only."""
    best = report.get("best")
    lucky = (
        f"The best bet ({best['symbol']} on {best['day']}) paid {best['times']} times its cost "
        f"and was {best['share_of_wins']:.0%} of all winnings. Without it the money would be "
        f"${report['end_without_best']:,.0f}.\n"
        if best
        else "No bet made money.\n"
    )
    reasons = ", ".join(f"{why}: {n}" for why, n in {**skipped, **report["skipped"]}.items())
    return (
        f"$12,500 became ${report['end']:,.0f} (lowest point ${report['lowest']:,.0f}). "
        f"{report['bets']} bets: {report['won']} made money, {report['to_zero']} went to zero. "
        f"Average profit per dollar bet: {report['average_gain']:+.2f}.\n{lucky}"
        f"Bets that couldn't be made: {reasons or 'none'}."
    )


def run_idea(name, thesis, code, market, *, improve=None) -> dict:
    """Check, improve and test one idea. Returns its record; its code is in record['code']."""
    record = {
        "ts": datetime.now(UTC).isoformat(timespec="seconds"),
        "name": name,
        "thesis": thesis,
        "stage": "",
        "passed": False,
        "why": "",
        "drafts": 1,
        "code": code,
    }
    checked = evaluate(code, market.tables)
    if not checked.ok:
        record["stage"] = checked.stage
        record["why"] = "; ".join(checked.violations) or checked.error
        return record
    best = _train(code, checked, market)
    latest = best
    for _ in range(REVISIONS if improve else 0):
        new_code = improve(name, thesis, latest["code"], latest["notes"])
        record["drafts"] += 1
        checked = evaluate(new_code, market.tables)
        if not checked.ok:
            continue
        latest = _train(new_code, checked, market)
        if latest["report"]["end"] > best["report"]["end"]:
            best = latest
    settings = best["settings"]
    early, late, result, skipped = engine.test(settings, best["scores"], market)
    hold = engine.holding(market, market.unseen)
    passed, why = engine.verdict(late, hold)
    record |= {
        "stage": "tested",
        "code": best["code"],
        "settings": settings.__dict__,
        "train": early,
        "train_holding": engine.holding(market, market.train),
        "unseen": late,
        "unseen_holding": hold,
        "passed": passed,
        "why": why,
        "skipped": skipped,
        "curve": {
            "dates": [d.strftime("%Y-%m-%d") for d in result.daily.index],
            "equity": [round(float(v) / engine.START_MONEY, 4) for v in result.daily],
        },
        "late": {},
    }
    for hour in LATE_STARTS:
        _, at, _, _ = engine.test(
            settings, best["scores"], market, entry=engine.pd.Timedelta(hours=hour)
        )
        record["late"][str(hour)] = {k: at[k] for k in ("end", "bets", "won", "to_zero")}
    return record


def _train(code, checked, market) -> dict:
    """Runs only the training days, so nothing in the notes can come from the unseen ones."""
    settings = read_settings(code)
    first_unseen = market.unseen[0]
    scores = {s: x.where(x.index < first_unseen) for s, x in checked.positions.items()}
    by_day, skipped = engine.plan(settings, scores, market)
    by_day = engine.price_bets(by_day, settings, market, skipped)
    report, _ = engine.report(by_day, settings, market.train)
    return {
        "code": code,
        "settings": settings,
        "scores": checked.positions,
        "report": report,
        "notes": training_notes(report, settings, skipped),
    }


def history_lines(paths: Paths) -> list[str]:
    """Earlier ideas for the strategist: passed or not, never the final test's numbers."""
    lines = []
    for r in read_jsonl(paths.rounds):
        outcome = (
            f"stopped at {r['stage']}: {r['why'][:80]}"
            if r["stage"] != "tested"
            else f"{'passed' if r['passed'] else 'failed'} the final test; training months: "
            f"$12,500 became ${r['train']['end']:,.0f} in {r['train']['bets']} bets"
        )
        lines.append(f"{r['name']} ({outcome}): {r['thesis'][:200]}")
    return lines[-100:]


def save(record: dict, paths: Paths, strategies: Path = STRATEGIES) -> None:
    folder = strategies / "tried"
    folder.mkdir(parents=True, exist_ok=True)
    code = record["code"]
    if engine_doc(code) is None:  # say what it bets on at the top of the file
        code = f'"""{record["thesis"]}"""\n\n{code}'
    (folder / f"{record['name']}.py").write_text(code, encoding="utf-8")
    append_jsonl(paths.rounds, {k: v for k, v in record.items() if k != "code"})


def summary(r: dict) -> str:
    if r["stage"] != "tested":
        return f"{r['name']}: stopped at {r['stage']}: {r['why'][:300]}"
    lines = [f"{r['name']}: {'PASSED' if r['passed'] else 'not passed'} {r['why']}"]
    lines.append(f"  {r['thesis']}")
    lines.append(f"  {r['settings']}")
    for label in ("train", "unseen"):
        x = r[label]
        lines.append(
            f"  {label}: $12,500 -> ${x['end']:,.0f} (stocks ${r[label + '_holding']:,.0f}, lowest "
            f"${x['lowest']:,.0f}), {x['bets']} bets, {x['won']} won, {x['to_zero']} to zero, "
            f"avg {x['average_gain']:+.2f}, best {x.get('best')}, without it "
            f"${x.get('end_without_best', x['end']):,.0f}"
        )
    lines.append(f"  starting late: {r['late']}")
    lines.append(f"  skipped: {r['skipped']} {r['train']['skipped']}")
    return "\n".join(lines)


def load(synthetic: bool) -> engine.BetMarket:
    from trading.options.daily_loop import load_data

    market = load_data(synthetic)
    if synthetic:
        from trading.options.bigbets.synthetic import SyntheticBetPrices

        return engine.BetMarket(market, SyntheticBetPrices(market.minutes))
    prices = BetPrices(market.quotes.client, Path("data/options/bets.db"))
    return engine.BetMarket(market, prices)


def write_site(paths: Paths) -> None:
    """Every tested idea, best training result first, for the dashboard."""
    tested = [r for r in read_jsonl(paths.rounds) if r["stage"] == "tested"]
    paths.site.mkdir(parents=True, exist_ok=True)
    out = {
        "updated": datetime.now(UTC).isoformat(timespec="seconds"),
        "tried": len(read_jsonl(paths.rounds)),
        "ideas": sorted(tested, key=lambda r: -r["train"]["end"]),
    }
    (paths.site / "ideas.json").write_text(json.dumps(out) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--ai-rounds", type=int, default=0)
    parser.add_argument("--files", default="", help="test the .py files in this folder instead")
    parser.add_argument("--daily-cap", type=int, default=40)
    parser.add_argument("--synthetic", action="store_true", help="made-up prices")
    parser.add_argument("--root", default=".", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    paths = Paths(Path(args.root), desk="bigbets")
    strategies = paths.root / STRATEGIES
    market = load(args.synthetic)
    for file in sorted(Path(args.files).glob("*.py")) if args.files else []:
        code = file.read_text("utf-8")
        thesis = " ".join((engine_doc(code) or file.stem).split())
        record = run_idea(file.stem, thesis, code, market)
        save(record, paths, strategies)
        print(summary(record), flush=True)
    if args.ai_rounds:
        ai_rounds(args.ai_rounds, market, paths, strategies, args.daily_cap)
    write_site(paths)
    return 0


def engine_doc(code: str) -> str | None:
    import ast

    try:
        return ast.get_docstring(ast.parse(code))
    except SyntaxError:
        return None


def ai_rounds(count: int, market, paths: Paths, strategies: Path, daily_cap: int) -> None:
    from agentcall import AgentCallError, DailyCapExceeded

    from trading.core import rounds, strategist
    from trading.options.bigbets.strategist import BRIEF, STYLES

    ready, why = rounds.claude_ready()
    if not ready:
        rounds.warn(f"No new ideas: {why}.")
        return
    calls = {"cost_log": str(paths.agent_costs), "daily_cap": daily_cap}
    improver = rounds.make_improver(BRIEF, cost_log=paths.agent_costs, daily_cap=daily_cap)
    for i in range(count):
        earlier = read_jsonl(paths.rounds)
        style = STYLES[len(earlier) % len(STYLES)]
        try:
            idea = strategist.propose(
                BRIEF,
                [],
                [],
                sorted(market.market.minutes),
                history=history_lines(paths),
                required_kind=style,
                **calls,
            )
            name = _unused(idea.name, strategies)
            code = idea.code
            checked = evaluate(code, market.tables)
            if checked.stage in ("sandbox", "contract"):
                code, _ = strategist.fix(BRIEF, name, idea.thesis, code, checked.error, **calls)
            record = run_idea(name, idea.thesis, code, market, improve=lambda *a: improver(*a)[0])
        except DailyCapExceeded as exc:
            print(f"Stopping: {exc}")
            return
        except AgentCallError as exc:
            print(f"Round {i + 1}: the agent call failed, skipping. {exc}")
            continue
        record["style"] = style
        save(record, paths, strategies)
        print(summary(record), flush=True)


def _unused(name: str, strategies: Path) -> str:
    taken = {f.stem for f in strategies.rglob("*.py")}
    found, i = name, 2
    while found in taken:
        found, i = f"{name}_{i}", i + 1
    return found


if __name__ == "__main__":
    sys.exit(main())
