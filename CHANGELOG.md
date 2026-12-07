# Changelog

## 0.1.1 - 2026-12-07

- KYB: the API now refuses a single request with more than 25 businesses (HTTP 400, `code` `too_many_entities`,
  `limit`, `received`) instead of answering the first 25. `screen_many` already sends 25 per request; its docs and
  tests now pin that it never sends more and surfaces the error body on `TensorustError.body`.
- Router: `route`, `models` and `benchmark` docs cover the current models the service now routes (GPT-5.x/6.x,
  Claude 4.x/5.x, Gemini 3.x/4 and others) and the `quality_source` of each candidate: `sprout` (measured) or
  `arena` (estimated from the Arena rating). Without `models`, candidates are the catalog models estimated to cost
  no more than `baseline`.
- `check_grounding`: documents the short-answer rule (`short_answer_rule`) and that the question counts as support.
- Live tests: short fabricated answer flagged, current-model routing, KYB over-limit 400.

## 0.1.0

- `Router`: `route`, `report_usage`, `usage`, `decide` (OpenAI Decisions shape), `models`, `benchmark`, `check_grounding`.
- `KYB`: `screen`, `screen_many` (25 per request, input order kept), `organization`.
- `check_grounding` and `screen` shortcuts; `TensorustError`.
