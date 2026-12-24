"""Put worker.js on Cloudflare and tell the dashboard its address. Run by the "live prices"
workflow (.github/workflows/live-prices.yml), which has the keys as GitHub secrets.

1. Finds the Cloudflare account the token belongs to.
2. Makes sure the account has a free workers.dev address.
3. Uploads worker.js and its secrets (the Alpaca paper keys).
4. Asks the new address for prices, and only then writes it to site/data/live.json.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "site/data/live.json"
API = "https://api.cloudflare.com/client/v4"
WORKER = "trading-desk-prices"
WRANGLER = ["npx", "--yes", "wrangler@4"]
SECRETS = (
    "ALPACA_API_KEY",
    "ALPACA_SECRET_KEY",
    "ALPACA_OPTIONS_API_KEY",
    "ALPACA_OPTIONS_SECRET_KEY",
)


def cloudflare(method: str, path: str, body: dict | None = None) -> dict:
    """One Cloudflare API call. Returns the answer, including its own errors."""
    request = urllib.request.Request(
        f"{API}{path}",
        method=method,
        data=json.dumps(body).encode() if body else None,
        headers={
            "Authorization": f"Bearer {os.environ['CLOUDFLARE_API_TOKEN']}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as res:
            return json.load(res)
    except urllib.error.HTTPError as err:
        try:
            return json.load(err)
        except ValueError:
            return {"success": False, "errors": [{"message": f"HTTP {err.code}"}]}


def account_id() -> str:
    given = os.getenv("CLOUDFLARE_ACCOUNT_ID")
    if given:
        return given
    answer = cloudflare("GET", "/accounts")
    accounts = answer.get("result") or []
    if len(accounts) != 1:
        sys.exit(
            f"The token can see {len(accounts)} Cloudflare accounts {answer.get('errors') or ''}. "
            "Add the account's ID as the CLOUDFLARE_ACCOUNT_ID secret."
        )
    return accounts[0]["id"]


def workers_address(account: str) -> str:
    """The account's workers.dev name, claimed now if it has none."""
    found = (cloudflare("GET", f"/accounts/{account}/workers/subdomain").get("result") or {}).get(
        "subdomain"
    )
    if found:
        return found
    name = f"trading-desk-{account[:8]}"
    answer = cloudflare("PUT", f"/accounts/{account}/workers/subdomain", {"subdomain": name})
    if not answer.get("success"):
        sys.exit(f"Couldn't claim a workers.dev address: {answer.get('errors')}")
    return name


def wrangler(*args: str, account: str, stdin: str | None = None) -> None:
    env = {**os.environ, "CLOUDFLARE_ACCOUNT_ID": account}
    subprocess.run([*WRANGLER, *args], cwd=HERE, env=env, input=stdin, text=True, check=True)


def check(url: str, tries: int = 36) -> dict:
    """The Worker's answer. A brand new address can take several minutes to get its certificate."""
    error = ""
    for _ in range(tries):
        try:
            # Cloudflare turns away Python's default browser name.
            request = urllib.request.Request(url, headers={"User-Agent": "trading-desk-deploy"})
            with urllib.request.urlopen(request, timeout=20) as res:
                return json.load(res)
        except (OSError, ValueError) as err:
            error = str(err)
            time.sleep(10)
    sys.exit(f"The Worker is up but didn't answer with prices: {error}")


def main() -> int:
    account = account_id()
    base = f"https://{WORKER}.{workers_address(account)}.workers.dev"
    wrangler("deploy", account=account)
    secrets = {name: os.environ[name] for name in SECRETS if os.getenv(name)}
    wrangler("secret", "bulk", account=account, stdin=json.dumps(secrets))
    answer = check(f"{base}/account")
    print(f"Live: {len(answer['positions'])} positions, updated {answer['updated']}")
    OUT.write_text(json.dumps({"url": base}) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
