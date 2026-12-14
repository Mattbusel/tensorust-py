"""``tensorust`` command line.

    tensorust spend-audit usage.csv [more files...] [--json]

Free AI spend audit of OpenAI or Anthropic usage exports, AWS Cost and Usage Reports (Bedrock), Google Cloud
billing exports (Vertex AI), Azure cost exports (Azure OpenAI), OpenRouter activity, or a CSV with
``date, model, input_tokens, output_tokens``. Prints the monthly spend and how much of it can be saved.
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from ._http import VERSION, TensorustError

CHANNEL = "cli-python"


def _money(x: float) -> str:
    return f"${x:,.2f}"


def _spend_audit(args: argparse.Namespace) -> int:
    from .spend import Spend

    client = Spend(base_url=args.base_url)
    status = 0
    for path in args.files:
        try:
            r = client.audit_file(path, channel=CHANNEL)
        except OSError as e:
            print(f"{path}: {e}", file=sys.stderr)
            status = 1
            continue
        except TensorustError as e:
            print(f"{path}: {e}", file=sys.stderr)
            status = 1
            continue
        if args.json:
            print(json.dumps({"file": path, **r}, indent=1))
            continue
        period = r.get("period") or {}
        print(f"{path}")
        print(f"  sources        {', '.join(r.get('sources') or []) or '-'}")
        print(f"  period         {period.get('first_day', '?')} to {period.get('last_day', '?')}"
              f" ({period.get('days', 0)} days)")
        print(f"  spend          {_money(r.get('total_usd', 0))} in the period,"
              f" {_money(r.get('monthly_usd', 0))} a month")
        print(f"  models         {r.get('models', 0)}")
        saved = r.get("savings_found_monthly_usd") or 0
        print(f"  savings found  {_money(saved)} a month, {_money(r.get('savings_found_yearly_usd') or 0)} a year"
              f" ({r.get('savings_pct') or 0}%) across {r.get('recommendations', 0)} recommendations")
        print("")
        if saved > 0:
            print(f"  The plan lists each recommendation with its exact monthly dollars: {r.get('unlock')}")
        else:
            print(f"  Track spend by team and key, alerts and budgets: {r.get('unlock')}")
        print("")
    return status


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="tensorust", description="Tensorust command line.")
    p.add_argument("--version", action="version", version=f"tensorust {VERSION}")
    sub = p.add_subparsers(dest="command")
    a = sub.add_parser("spend-audit", help="free AI spend audit of usage or billing exports",
                       description="Free AI spend audit: monthly spend and the savings found in OpenAI, Anthropic, "
                                   "Bedrock (AWS CUR), Vertex AI (GCP billing), Azure OpenAI or OpenRouter exports.")
    a.add_argument("files", nargs="+", help="export files (CSV or JSON, up to 4 MB each)")
    a.add_argument("--json", action="store_true", help="print the raw JSON answer")
    a.add_argument("--base-url", default="https://spend.tensorust.com", help=argparse.SUPPRESS)
    a.set_defaults(func=_spend_audit)
    args = p.parse_args(argv)
    if not getattr(args, "func", None):
        p.print_help()
        return 2
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
