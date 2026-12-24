mkdir -p out
git config user.name "github-actions[bot]"; git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
save() { git checkout -q -B big-bets-results; git add -A runs/bigbets site/data/bigbets trading/options/bigbets/strategies; git commit -qm "Big bets results"; git push -qf origin HEAD:refs/heads/big-bets-results; }
uv run python -m trading.options.bigbets.lab --files trading/options/bigbets/strategies/tried; save
for i in 1 2 3 4 5 6 7 8 9 10 11 12; do uv run python -m trading.options.bigbets.lab --ai-rounds 1 --daily-cap 60; save; done
