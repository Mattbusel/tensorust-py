from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

Json = Dict[str, Any]
# transport(method, url, headers, body, timeout) -> (status, response bytes)
Transport = Callable[[str, str, Mapping[str, str], Optional[bytes], float], Tuple[int, bytes]]
VERSION = "0.3.0"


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


def _qv(v: Any) -> Any:
    if isinstance(v, (list, tuple)):
        return ",".join(str(x) for x in v)
    if isinstance(v, bool):
        return "true" if v else "false"
    return v


class _Api:
    def __init__(self, base_url: str, headers: Mapping[str, str], timeout: float,
                 transport: Optional[Transport]) -> None:
        self.base_url = base_url.rstrip("/")
        self.headers = {"accept": "application/json", "user-agent": f"tensorust-python/{VERSION}", **headers}
        self.timeout = timeout
        self.transport = transport or urllib_transport

    def call(self, method: str, path: str, body: Optional[Mapping[str, Any]] = None,
             query: Optional[Mapping[str, Any]] = None, *, raw_body: Optional[bytes] = None,
             content_type: str = "application/octet-stream") -> Json:
        status, raw = self.send(method, path, body, query, raw_body=raw_body, content_type=content_type)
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

    def send(self, method: str, path: str, body: Optional[Mapping[str, Any]] = None,
             query: Optional[Mapping[str, Any]] = None, *, raw_body: Optional[bytes] = None,
             content_type: str = "application/octet-stream", accept: Optional[str] = None) -> Tuple[int, bytes]:
        """One request; returns (status, raw bytes) without parsing (used for non-JSON answers)."""
        url = self.base_url + path
        q = {k: _qv(v) for k, v in (query or {}).items() if v is not None}
        if q:
            url += "?" + urllib.parse.urlencode(q)
        headers = dict(self.headers)
        if accept:
            headers["accept"] = accept
        data = None
        if raw_body is not None:
            headers["content-type"] = content_type
            data = raw_body
        elif body is not None:
            headers["content-type"] = "application/json"
            data = json.dumps({k: v for k, v in body.items() if v is not None}).encode()
        try:
            return self.transport(method, url, headers, data, self.timeout)
        except OSError as e:
            raise TensorustError(f"{self.base_url} unreachable: {e}") from e

    def request(self, method: str, path: str, *, query: Optional[Mapping[str, Any]] = None,
                headers: Optional[Mapping[str, Optional[str]]] = None, body: Optional[Mapping[str, Any]] = None,
                raw_body: Optional[bytes] = None, content_type: str = "application/octet-stream",
                kind: str = "json") -> Any:
        """Generated clients call this. ``kind``: json, text, bytes, auto (JSON when the answer parses, else text)
        or bytes_or_json (JSON when it parses, else raw bytes)."""
        extra = {k: v for k, v in (headers or {}).items() if v is not None}
        saved = self.headers
        if extra:
            self.headers = {**self.headers, **extra}
        try:
            status, raw = self.send(method, path, body, query, raw_body=raw_body, content_type=content_type)
        finally:
            self.headers = saved
        parsed: Any = None
        try:
            parsed = json.loads(raw.decode("utf-8")) if raw and raw.lstrip()[:1] in (b"{", b"[") else None
        except ValueError:
            parsed = None
        if status >= 400:
            payload = parsed if isinstance(parsed, dict) else {}
            err = payload.get("error") or payload.get("message") or f"HTTP {status}"
            if isinstance(err, dict):
                err = err.get("message") or json.dumps(err)
            raise TensorustError(str(err), status, payload)
        if kind == "bytes" or (kind == "bytes_or_json" and parsed is None):
            return raw
        if kind == "text" or (kind == "auto" and parsed is None):
            return raw.decode("utf-8", "replace")
        return parsed if parsed is not None else {}

    def text(self, method: str, path: str, query: Optional[Mapping[str, Any]] = None,
             accept: str = "text/plain") -> str:
        status, raw = self.send(method, path, None, query, accept=accept)
        if status >= 400:
            try:
                payload = json.loads(raw.decode() or "{}")
            except ValueError:
                payload = {}
            err = payload.get("error") if isinstance(payload, dict) else None
            raise TensorustError(str(err or f"HTTP {status}"), status, payload if isinstance(payload, dict) else {})
        return raw.decode("utf-8", "replace")
