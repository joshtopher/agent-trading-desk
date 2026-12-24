# Live prices

The dashboard is a public page, so it can't hold the Alpaca keys. This small
[Cloudflare Worker](https://developers.cloudflare.com/workers/) holds them as secrets and
hands the page the paper account with prices that are seconds old.

It only reads: it calls `GET /v2/account` and `GET /v2/positions` on Alpaca's paper API, and
gets the newest prices of two funds that follow the market. It can't trade. The page asks it every 30 seconds while someone has it open.
Without it, the page shows prices from the last daily run.

## Set it up (free)

1. Make a free account at [dash.cloudflare.com](https://dash.cloudflare.com).
2. Create an API token with the **Edit Cloudflare Workers** permissions, for your account only.
3. In this repo: **Settings** > **Secrets and variables** > **Actions** > **New repository
   secret**. Name `CLOUDFLARE_API_TOKEN`, value the token.
4. **Actions** > **live prices** > **Run workflow**.

The workflow does the rest: it uploads `worker.js`, gives it the Alpaca keys from the GitHub
secrets, checks that prices come back, and saves its address in `site/data/live.json`, where
the dashboard finds it.
