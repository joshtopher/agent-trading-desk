"""Ask the real strategist of each desk for one idea, with the real logs. Saves nothing."""
from trading.core import pipeline, strategist
from trading.core.paths import Paths
from trading.options.strategist import BRIEF as O
from trading.stocks.strategist import BRIEF as S
for desk, brief in (("stocks", S), ("options", O)):
    p = Paths(desk=desk); counts, blocked = pipeline.family_counts(p)
    r = strategist.propose(brief, pipeline.leaderboard(p), pipeline.recent_rejections(p), ["SPY", "AAPL"],
        history=pipeline.idea_history(p), family_counts=counts, blocked_families=blocked, cost_log=None, daily_cap=None)
    print("IDEA", desk, r.name, r.family, r.cost_usd, len(r.code), "|", r.thesis.replace("\n", " "))
