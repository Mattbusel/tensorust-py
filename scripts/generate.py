"""Generate the typed API clients in src/tensorust/ from the OpenAPI 3.1 specs in specs/.

    python scripts/generate.py            # writes src/tensorust/{feed,prices,uas,sbom,budget,fin,scout}.py
    python scripts/generate.py --fetch    # refreshes specs/ from the live /openapi.json first

Response models are TypedDicts (total=False, so new server fields never break callers); one method per
operation, named after its operationId in snake_case.
"""
from __future__ import annotations

import json
import keyword
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPECS = ROOT / "specs"
OUT = ROOT / "src" / "tensorust"

LIVE = {
    "feed": "https://feed.tensorust.com/openapi.json",
    "prices": "https://prices.tensorust.com/openapi.json",
    "uas": "https://uas.tensorust.com/openapi.json",
    "pro": "https://sbom.tensorust.com/openapi.json",
}

# module -> (spec, class name, base url, env var, tag filter, checkout url, doc line, skipped operationIds)
MODULES = {
    "feed": ("feed", "Feed", "https://feed.tensorust.com", "TENSORUST_FEED_API_KEY", None,
             "https://tensorust.com/restricted-parties?channel=sdk",
             "US restricted-parties screening: screen, batch, exposure, as-of evidence, change feed, watchlist, "
             "alerts, geofence lists and signed 'screened by Tensorust' badges.",
             {"root", "openapi", "latestFileHead", "geofenceFileHead"}),
    "prices": ("prices", "Prices", "https://prices.tensorust.com", "TENSORUST_PRICES_API_KEY", None,
               "https://prices.tensorust.com/checkout?plan=pro&interval=month&channel=sdk",
               "llm-prices Pro: hourly LLM API price table, change log, per-model history, bill and cost optimizer, "
               "price alerts and exports.", set()),
    "uas": ("uas", "UAS", "https://uas.tensorust.com", "TENSORUST_UAS_API_KEY", None,
            "https://uas.tensorust.com/api/checkout?plan=pro&channel=sdk",
            "UAS Pro: drone Remote ID fusion and spoofing analysis, FAA airspace checks, MISB ST 0601 KLV analysis "
            "and repair, flights, incidents, zones, alerts and a CoT feed.", set()),
    "sbom": ("pro", "SBOM", "https://sbom.tensorust.com", "TENSORUST_SBOM_API_KEY", {"sbom", "account"},
             "https://sbom.tensorust.com/api/checkout?product=sbom&plan=pro&channel=sdk",
             "SBOM attestation: signed, hash-chained release receipts, advisories, policy, VEX and embeddable "
             "attestation badges.", set()),
    "budget": ("pro", "Budget", "https://budget.tensorust.com", "TENSORUST_BUDGET_API_KEY", {"budget", "account"},
               "https://budget.tensorust.com/api/checkout?product=budget&plan=pro&channel=sdk",
               "LLM budget guard: check, lease, record and settle spend against per-scope budgets.", set()),
    "fin": ("pro", "Fin", "https://fin.tensorust.com", "TENSORUST_FIN_API_KEY", {"fin", "account"},
            "https://fin.tensorust.com/api/checkout?product=fin&plan=pro&channel=sdk",
            "Fin: run financial analytics jobs and scheduled monitors.", set()),
    "scout": ("pro", "Scout", "https://scout.tensorust.com", "TENSORUST_SCOUT_API_KEY", {"scout", "account"},
              "https://scout.tensorust.com/api/checkout?product=scout&plan=pro&channel=sdk",
              "Scout: shared operational memory for AI coding agents: record actions, ask before running a command, "
              "failures and shared procedures.", set()),
}

JSON_TYPES = ("application/json",)


def snake(s: str) -> str:
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s)
    s = re.sub(r"[^0-9a-zA-Z]+", "_", s).strip("_").lower()
    return s + "_" if keyword.iskeyword(s) or s in {"from", "format", "id", "type", "filter", "list"} else s


def pyname(name: str) -> str:
    n = re.sub(r"[^0-9a-zA-Z_]", "_", name)
    return n + "_" if keyword.iskeyword(n) else n


def ptype(s: dict, schemas: dict) -> str:
    if not isinstance(s, dict) or not s:
        return "Any"
    if "$ref" in s:
        return f'"{s["$ref"].split("/")[-1]}"'
    if "const" in s:
        return {str: "str", bool: "bool", int: "int", float: "float"}.get(type(s["const"]), "Any")
    for k in ("oneOf", "anyOf"):
        if k in s:
            opts = {ptype(x, schemas) for x in s[k]}
            return "Any" if len(opts) != 1 else opts.pop()
    if "allOf" in s:
        return ptype(s["allOf"][0], schemas) if len(s["allOf"]) == 1 else "Dict[str, Any]"
    t = s.get("type")
    if isinstance(t, list):
        non_null = [x for x in t if x != "null"]
        inner = ptype({**s, "type": non_null[0]}, schemas) if len(non_null) == 1 else "Any"
        return f"Optional[{inner}]" if "null" in t and inner != "Any" else inner
    if t == "string":
        return "str"
    if t == "integer":
        return "int"
    if t == "number":
        return "float"
    if t == "boolean":
        return "bool"
    if t == "null":
        return "None"
    if t == "array":
        return f"List[{ptype(s.get('items', {}), schemas)}]"
    if t == "object" or "properties" in s:
        ap = s.get("additionalProperties")
        if isinstance(ap, dict) and not s.get("properties"):
            return f"Dict[str, {ptype(ap, schemas)}]"
        return "Dict[str, Any]"
    return "Any"


def models(schemas: dict, used: set[str]) -> list[str]:
    out = []
    for name in sorted(used):
        s = schemas[name]
        props = s.get("properties")
        if s.get("allOf"):
            props = {}
            for part in s["allOf"]:
                if "$ref" in part:
                    props.update(schemas[part["$ref"].split("/")[-1]].get("properties", {}))
                props.update(part.get("properties", {}))
        doc = (s.get("description") or "").strip().replace('"""', "'")
        if props:
            fields = ",\n".join(f'    "{k}": {ptype(v, schemas)}' for k, v in props.items())
            out.append(f'{name} = TypedDict("{name}", {{\n{fields},\n}}, total=False)')
            if doc:
                out[-1] = f"# {doc.splitlines()[0][:110]}\n" + out[-1]
        else:
            out.append(f"{name} = {ptype(s, schemas).strip(chr(34))}")
    return out


def refs(obj, schemas: dict, acc: set[str]) -> None:
    if isinstance(obj, dict):
        r = obj.get("$ref")
        if isinstance(r, str) and r.startswith("#/components/schemas/"):
            n = r.split("/")[-1]
            if n not in acc:
                acc.add(n)
                refs(schemas[n], schemas, acc)
        for v in obj.values():
            refs(v, schemas, acc)
    elif isinstance(obj, list):
        for v in obj:
            refs(v, schemas, acc)


def doc_text(o: dict) -> str:
    text = (o.get("summary") or "").strip()
    desc = (o.get("description") or "").strip()
    if desc and desc != text:
        text = f"{text}\n\n{desc}" if text else desc
    text = text.replace("\\", "\\\\").replace('"""', "'''")
    lines = []
    for para in text.split("\n"):
        while len(para) > 104:
            cut = para.rfind(" ", 0, 104)
            cut = cut if cut > 20 else 104
            lines.append(para[:cut])
            para = para[cut:].lstrip()
        lines.append(para)
    return "\n        ".join(lines)


def method(path: str, verb: str, o: dict, schemas: dict) -> tuple[str, set[str]]:
    used: set[str] = set()
    name = snake(o["operationId"])
    params = o.get("parameters", [])
    pos, kw, q, hdr = [], [], [], []
    for p in params:
        arg = snake(p["name"]) if p["in"] != "path" else pyname(p["name"])
        t = ptype(p.get("schema", {}), schemas)
        if p["in"] == "path":
            pos.append(f"{arg}: str")
        elif p["in"] == "query":
            if p.get("required"):
                pos.append(f"{arg}: {t}")
            else:
                kw.append(f"{arg}: Optional[{t}] = None" if not t.startswith("Optional") else f"{arg}: {t} = None")
            q.append((p["name"], arg))
        elif p["in"] == "header":
            kw.append(f"{arg}: Optional[str] = None")
            hdr.append((p["name"], arg))
    body_ct = list(o.get("requestBody", {}).get("content", {}).keys())
    body_required = o.get("requestBody", {}).get("required", False)
    send = ""
    if "application/json" in body_ct:
        sch = o["requestBody"]["content"]["application/json"].get("schema", {})
        refs(sch, schemas, used)
        bt = ptype(sch, schemas)
        bt = "Mapping[str, Any]" if bt in ("Dict[str, Any]", "Any") else f"Union[{bt}, Mapping[str, Any]]"
        alt = [c for c in body_ct if c != "application/json"]
        if alt:
            kw.insert(0, f"body: Optional[{bt}] = None")
            altname = "csv" if "text/csv" in alt else "data"
            altt = "str" if altname == "csv" else "bytes"
            kw.insert(1, f"{altname}: Optional[{altt}] = None")
            ct = "text/csv" if altname == "csv" else alt[0]
            conv = ".encode()" if altname == "csv" else ""
            send = (f"raw_body={altname}{conv} if {altname} is not None else None, content_type=\"{ct}\", "
                    f"body=None if {altname} is not None else (body if body is not None else {{}})")
        elif body_required:
            pos.append(f"body: {bt}")
            send = "body=body"
        else:
            kw.insert(0, f"body: Optional[{bt}] = None")
            send = "body=body if body is not None else {}"
    elif body_ct:
        pos.append("data: bytes")
        send = f'raw_body=data, content_type="{body_ct[0]}"'
    elif verb in ("post", "put"):
        send = ""
    # response
    ok = {c: r for c, r in o.get("responses", {}).items() if c.startswith("2")}
    cts = sorted({ct for r in ok.values() for ct in r.get("content", {})})
    rtype, kind = "Any", "auto"
    json_schema = None
    for r in ok.values():
        js = r.get("content", {}).get("application/json", {}).get("schema")
        if js:
            json_schema = js
            break
    if json_schema is not None:
        refs(json_schema, schemas, used)
        rtype = ptype(json_schema, schemas)
    others = [c for c in cts if c not in JSON_TYPES]
    binary = any(c in ("application/octet-stream",) for c in others)
    if not cts:
        kind = "auto"
    elif not others:
        kind = "json"
    elif json_schema is None:
        kind = "bytes" if binary else "text"
        rtype = "bytes" if binary else "str"
    else:
        rtype = f"Union[{rtype}, {'bytes' if binary else 'str'}]"
        kind = "bytes_or_json" if binary else "auto"
    sig = ", ".join(["self"] + pos + (["*"] + kw if kw else []))
    pathexpr = re.sub(r"\{([^}]+)\}", lambda m: "{_q(" + pyname(m.group(1)) + ")}", path)
    lines = [f"    def {name}({sig}) -> {rtype}:"]
    lines.append(f'        """{doc_text(o)}\n\n        ``{verb.upper()} {path}``\n        """')
    qd = ", ".join(f'"{n}": {a}' for n, a in q)
    hd = ", ".join(f'"{n}": {a}' for n, a in hdr)
    pstr = f'f"{pathexpr}"' if "{" in pathexpr else f'"{pathexpr}"'
    call = f'self._api.request("{verb.upper()}", {pstr}, query={{{qd}}}' + (f", headers={{{hd}}}" if hdr else "")
    if send:
        call += ", " + send
    call += f', kind="{kind}")'
    lines.append(f"        return {call}  # type: ignore[no-any-return]")
    return "\n".join(lines), used


def gen_module(mod: str) -> str:
    spec_name, cls, base, env, tags, checkout, blurb, skip = MODULES[mod]
    spec = json.loads((SPECS / f"{spec_name}.openapi.json").read_text(encoding="utf-8"))
    schemas = spec.get("components", {}).get("schemas", {})
    methods, used = [], set()
    for path, item in spec["paths"].items():
        for verb, o in item.items():
            if verb not in ("get", "post", "put", "delete", "patch") or o["operationId"] in skip:
                continue
            if tags is not None and not (set(o.get("tags", [])) & tags):
                continue
            src, u = method(path, verb, o, schemas)
            methods.append(src)
            used |= u
    model_src = "\n\n".join(models(schemas, used))
    envs = (env, "TENSORUST_API_KEY")
    if spec_name == "pro":
        envs = (env, "TENSORUST_PRO_API_KEY", "TENSORUST_API_KEY")
    title = spec["info"]["title"]
    version = spec["info"].get("version", "")
    return f'''# Generated by scripts/generate.py from {LIVE[spec_name]} ({version}). Do not edit by hand.
"""{title}: {blurb}

Get a key: {checkout}

    from tensorust.{mod} import {cls}
    client = {cls}()  # reads {", ".join(envs)}
"""
from __future__ import annotations

import os
import urllib.parse
from typing import Any, Dict, List, Mapping, Optional, TypedDict, Union

from ._http import Transport, _Api

DEFAULT_BASE_URL = "{base}"
CHECKOUT_URL = "{checkout}"
API_KEY_ENV = "{env}"
KEY_ENVS = {envs!r}


def _q(v: str) -> str:
    return urllib.parse.quote(str(v), safe="/")


{model_src}


class {cls}:
    """Client for {base}. Every method raises :class:`tensorust.TensorustError` on an HTTP error."""

    def __init__(self, api_key: Optional[str] = None, *, base_url: str = DEFAULT_BASE_URL, timeout: float = 60.0,
                 transport: Optional[Transport] = None) -> None:
        key = api_key or next((os.environ[v] for v in KEY_ENVS if os.environ.get(v)), "")
        self.has_key = bool(key)
        self._api = _Api(base_url, {{"authorization": f"Bearer {{key}}"}} if key else {{}}, timeout, transport)

{chr(10).join(chr(10) + m if i else m for i, m in enumerate(methods))}
'''


def main() -> None:
    if "--fetch" in sys.argv:
        for name, url in LIVE.items():
            req = urllib.request.Request(url, headers={"user-agent": "tensorust-python-generator"})
            with urllib.request.urlopen(req, timeout=30) as r:  # noqa: S310
                (SPECS / f"{name}.openapi.json").write_bytes(r.read())
    for mod in MODULES:
        (OUT / f"{mod}.py").write_text(gen_module(mod), encoding="utf-8", newline="\n")
        print("wrote", mod)


if __name__ == "__main__":
    main()
