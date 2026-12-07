# tensorust

Python clients for Tensorust APIs. Standard library only, Python 3.9+.

- `Router`: picks the cheapest model predicted to hold answer quality, per request. -85.6% cost vs always-GPT-4o on 6,637 held-out SPROUT prompts, quality 0.8493 vs 0.8482 ([method](https://router.tensorust.com/v1/benchmark)).
- `Router.check_grounding`: flags answers that state numbers or names their source does not contain. AUC 0.802 on the 2,700 RAGTruth test responses.
- `KYB`: screens a business against DoD 1260H, Section 889, FCC Covered, UFLPA, BIOSECURE, OFAC and the companies those parties own. Returns `hit`, `review` or `clear` with reasons.

## Install

```bash
pip install "git+https://github.com/Mattbusel/tensorust-py"
```

## Use

```python
from tensorust import Router, KYB

r = Router()  # TENSORUST_ROUTER_API_KEY; rate-limited demo without one
d = r.route([{"role": "user", "content": "Summarize this ticket"}], ["openai/gpt-4o", "openai/gpt-4o-mini"])
d["model"], d["est_savings_usd"]
# ...call d["model"] with your own provider key, then:
r.report_usage(d["decision_id"], input_tokens=812, output_tokens=140)

r.check_grounding(source="Revenue was $12.4 million in Q3.", answer="Revenue was $15 million.")
# {'hallucination_probability': ..., 'flagged': ..., 'unsupported': {'numbers': ['15'], 'names': []}}

KYB().screen("Hikvision")["decision"]          # 'review'; key "preview" is the sandbox
KYB().screen_many(["Acme Supply LLC", {"name": "MegaFon Investments (Cyprus) Limited"}])
```

## Pricing

- Router: 20% of measured savings (baseline list price minus routed list price on the tokens used). No savings, no fee. Your provider keys never leave your process.
- Grounding: $0.50 per 1,000 checks.
- KYB: $0.25 per business ($1.00 with the full control record); platform resale and revenue share at https://shop.tensorust.com/providers.

Keys: mattbusel@tensorust.com. MIT. Tensorust LLC.
