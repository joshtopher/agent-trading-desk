"""The trading program's two links to the GitHub repo: it reads the on/off switches, and saves
a small status file for the dashboard. Both use one token that only works on this repo."""

from __future__ import annotations

import base64
import json
import urllib.error
import urllib.request

API = "https://api.github.com/repos"
STATUS_BRANCH = "options-live"
STATUS_FILE = "status.json"


class GitHub:
    def __init__(self, repo: str, token: str):
        self.repo = repo
        self.file = STATUS_FILE
        self._token = token
        self._last = {}  # the last value read of each switch, for when GitHub is unreachable
        self._sha = None

    def _call(self, method: str, path: str, body: dict | None = None) -> dict:
        request = urllib.request.Request(
            f"{API}/{self.repo}/{path}",
            method=method,
            data=json.dumps(body).encode() if body else None,
            headers={
                "Authorization": f"Bearer {self._token}",
                "Accept": "application/vnd.github+json",
                "User-Agent": "agent-trading-desk",
            },
        )
        with urllib.request.urlopen(request, timeout=10) as res:
            return json.load(res)

    def switch(self, name: str) -> str:
        """A repo variable's value, "" if it isn't set. Keeps the last known value if GitHub
        doesn't answer."""
        try:
            self._last[name] = self._call("GET", f"actions/variables/{name}")["value"]
        except urllib.error.HTTPError as err:
            if err.code == 404:
                self._last[name] = ""
        except (OSError, ValueError, KeyError):
            pass
        return self._last.get(name, "")

    def save_status(self, status: dict) -> None:
        path = f"contents/{self.file}"
        if self._sha is None:
            try:
                self._sha = self._call("GET", f"{path}?ref={STATUS_BRANCH}")["sha"]
            except urllib.error.HTTPError as err:
                if err.code != 404:
                    raise
        body = {
            "message": f"Status {status['updated']}",
            "branch": STATUS_BRANCH,
            "content": base64.b64encode(json.dumps(status, indent=1).encode()).decode(),
            **({"sha": self._sha} if self._sha else {}),
        }
        try:
            self._sha = self._call("PUT", path, body)["content"]["sha"]
        except urllib.error.HTTPError:
            self._sha = None  # someone else changed the file: read it again next time
            raise


class NoGitHub:
    """For running without a token: orders stay off, and the status is only printed."""

    def switch(self, name: str) -> str:
        return ""

    def save_status(self, status: dict) -> None:
        pass
