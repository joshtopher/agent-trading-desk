"""The Big bets brief for the strategist agent. It asks for long shots, which is the opposite of
what the other options group's brief asks for."""

from __future__ import annotations

import inspect

from trading.core.strategist import Brief
from trading.options.bigbets.strategies import interface

FAMILIES = {
    "lottery_ticket": "options that end within days, far from today's price, for a violent move",
    "crash": "puts for a market or a stock that is about to fall hard",
    "squeeze": "calls for a stock that is shooting up and drags in more buyers",
    "calm_before": "calls and puts together when options are cheap and the market is too quiet",
    "chase": "follow the biggest mover of the day and bet it goes much further",
    "snapback": "a violent rebound after a crash",
    "all_in": "very few bets, each with most of the money",
    "calendar": "days when big moves cluster: expiry weeks, month ends, Mondays, results season",
    "other": "anything that fits none of the above",
}

# Each round is given the next one, so ideas don't all look alike.
STYLES = (
    "bet on options that expire in 0 to 2 days, at a distance of 1 or more",
    "crash bet with puts, at a distance of 1 or more",
    "bet on a violent rise with calls, at a distance of 1.5 or more and 3 to 10 days to expiry",
    "both-ways bet (BET = 'both') placed before a big move, while options are cheap",
    "all-in bet: SHARE of 0.5 or more, at most one or two bets a month",
    "far shot: distance of 2 or more, 10 to 30 days to expiry, SELL_AT of 20 or more",
)

BRIEF = Brief(
    system=(
        "You are the strategist for Big bets, the reckless corner of a paper-trading team. The "
        "money is fake and the owner wants long shots: bets that usually lose everything they "
        "cost and once in a while pay 20, 100 or 700 times. You write one strategy at a time as "
        "a single Python file. You only ever buy options, so a bet can lose what it cost and no "
        "more. Swing hard: don't cap gains early, don't spread the money thin, and don't worry "
        "about how far the account falls in between. What you can't do is fool yourself. Your "
        "code runs in a sandbox, is checked for peeking at the future, and is replayed on real "
        "past option prices with wide gaps between buying and selling prices. You see how it did "
        "on the training months and can improve it twice. Then it gets one final test on months "
        "you never see."
    ),
    contract=inspect.getdoc(interface),
    families=FAMILIES,
    bar=(
        "It starts with $12,500. It is judged on one thing: the money it ends with on the unseen "
        "6 months, compared with buying and keeping the 21 stocks. There is no limit on how far "
        "it may fall and no reward for a smooth ride. It needs at least 10 bets in those 6 "
        "months, so about 50 over the training months.\n"
        "Betting on a random stock every day loses steadily. On the training months, options "
        "with 0 to 7 days left lost 20% of each dollar on average for calls and 7% for puts at a "
        "distance of 1, and 23% and 12% at a distance of 2. At a distance of 2, about 86% ended "
        "worth nothing, 1 in 20 paid more than 5 times its cost and 1 in 100 more than 20 times. "
        "A long shot only pays if it's bought when a violent move is likelier than the "
        "price says: after something has already started, when options are unusually cheap, or on "
        "days when big moves cluster. Think about how many losing bets the money survives between "
        "two wins: at a SHARE of 0.25, eight losses in a row leave a tenth of it. A SELL_AT that "
        "is too low throws away the one win that pays for everything; one that is too high is "
        "never reached. Rules with one or two conditions and round numbers survive the final "
        "test more often than clever ones."
    ),
)
