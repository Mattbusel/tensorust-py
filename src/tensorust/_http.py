from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

Json = Dict[str, Any]
# transport(method, url, headers, body, timeout) -> (status, response bytes)
Transport = Callable[[str, str, Mapping[str, str], Optional[bytes], float], Tuple[int, bytes]]
VERSION = "0.1.1"


class TensorustError(Exception):
    """The API refused the request or could not be reached (``status`` None for network errors)."""

    def __init__(self, message: str, status: Optional[int] = None, body: Optional[Json] = None) -> None:
        super().__init__(message)
        self.status = status
        self.body = body or {}


def urllib_transport(method: str, url: str, headers: Mapping[str, str], body: Optional[bytes],
                     timeout: float) -> Tuple[int, bytes]:
    req = urllib.request.Request(url, data=body, headers=dict(headers), method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 (https base URLs)
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


class _Api:
    def __init__(self, base_url: str, headers: Mapping[str, str], timeout: float,
                 transport: Optional[Transport]) -> None:
        self.base_url = base_url.rstrip("/")
        self.headers = {"accept": "application/json", "user-agent": f"tensorust-python/{VERSION}", **headers}
        self.timeout = timeout
        self.transport = transport or urllib_transport

    def call(self, method: str, path: str, body: Optional[Mapping[str, Any]] = None,
             query: Optional[Mapping[str, Any]] = None) -> Json:
        url = self.base_url + path
        q = {k: v for k, v in (query or {}).items() if v is not None}
        if q:
            url += "?" + urllib.parse.urlencode(q)
        headers = dict(self.headers)
        data = None
        if body is not None:
            headers["content-type"] = "application/json"
            data = json.dumps({k: v for k, v in body.items() if v is not None}).encode()
        try:
            status, raw = self.transport(method, url, headers, data, self.timeout)
        except OSError as e:
            raise TensorustError(f"{self.base_url} unreachable: {e}") from e
        try:
            payload = json.loads(raw.decode() or "{}") if raw else {}
        except ValueError:
            payload = {}
        if not isinstance(payload, dict):
            payload = {"data": payload}
        if status >= 400:
            err = payload.get("error") or payload.get("message") or f"HTTP {status}"
            if isinstance(err, dict):
                err = err.get("message") or json.dumps(err)
            raise TensorustError(str(err), status, payload)
        return payload
