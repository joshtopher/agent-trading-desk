for t in 2026-12-22T15:05+00:00 2026-12-23T15:05+00:00 2026-12-24T15:05+00:00; do echo "=== $t"; uv run python -m trading.options.live.free_run --pretend $t; done
exit 0
