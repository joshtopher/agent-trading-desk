# Live prices

The dashboard is a public page, so it can't hold the Alpaca keys. This small
[Cloudflare Worker](https://developers.cloudflare.com/workers/) holds them as secrets and
hands the page the paper account's positions with prices that are seconds old.

It only reads: it calls `GET /v2/account` and `GET /v2/positions` on Alpaca's paper API and
nothing else, so it can't trade. The page asks it every 30 seconds while someone has it open.
Without it, the page shows prices from the last daily run.

## Set it up (about 5 minutes, free)

1. Sign in or sign up at [dash.cloudflare.com](https://dash.cloudflare.com).
2. **Workers & Pages** > **Create** > **Create Worker** (Hello World). Name it, for example
   `trading-desk-prices`, then **Deploy**.
3. **Edit code**, replace everything with [`worker.js`](worker.js), then **Deploy**.
4. **Settings** > **Variables and Secrets** > **Add**, type **Secret**, twice:
   - `ALPACA_API_KEY`: your Alpaca paper key
   - `ALPACA_SECRET_KEY`: your Alpaca paper secret

   These are the same paper keys as the GitHub secrets.
5. Open `https://<your worker>.workers.dev/account`. You should see your positions as JSON.
6. Put that address in `LIVE_ACCOUNT_URL` at the top of [`site/app.js`](../site/app.js).
