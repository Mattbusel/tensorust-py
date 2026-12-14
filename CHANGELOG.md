# Changelog

## 0.6.0 - 2026-12-14

- `tensorust.otel` (`pip install "tensorust[otel]"`): an OpenTelemetry `CostSpanProcessor` (and `CostSpanExporter`
  wrapper) that writes `gen_ai.usage.cost.amount`, `.currency`, `.source`, `.pricing.id` and `.pricing.version` on
  GenAI spans from OpenLLMetry, OpenInference, Logfire and the GenAI semantic conventions, priced from token counts
  with the free llm-prices table, plus the `gen_ai.client.operation.cost` histogram. `ProPriceSource` prices from
  the [llm-prices Pro](https://prices.tensorust.com/?channel=otel-python) live table instead (refreshed hourly).
  See [docs/otel.md](docs/otel.md).

## 0.5.0 - 2026-12-14

- `tensorust.feed.Feed`: global sanctions screening. `kyb_check` (POST /v1/kyb) screens a company, its owners and
  its officers against the OFAC SDN and non-SDN, UN Security Council, EU, UK, Canada and Australia sanctions lists
  and the US restricted lists, with the OFAC 50 Percent Rule and the EU and UK ownership-and-control tests over
  known and declared ownership. `global_lists`, `global_changes` and `global_as_of` (Global Pro) cover the global
  change log and point-in-time answers. `screen` and `screen_batch` include the global lists for global plan keys.
- Agent tool `tensorust_kyb_check`.

## 0.4.0 - 2026-12-14

- `tensorust.Spend`: client for AI Spend (https://spend.tensorust.com). `audit` / `audit_file` run the free audit
  of an OpenAI or Anthropic usage export, AWS CUR (Bedrock), Google Cloud billing export (Vertex AI), Azure cost
  export (Azure OpenAI) or OpenRouter activity and return the monthly spend and the savings found; with a plan key
  (`TENSORUST_SPEND_API_KEY`): `overview`, `savings`, `anomalies`, `budgets`, `budget_check`, `lease` / `settle` /
  `record`, `connect`, `upload`, `sync`, `route`, `reports`.
- `tensorust` command: `tensorust spend-audit usage.csv` prints the monthly spend and savings found
  (`pipx install tensorust`).
- Agent tools `tensorust_audit_ai_spend` (free), `tensorust_ai_spend_savings` and `tensorust_ai_spend_overview`.

## 0.3.0 - 2026-12-14

- Apache Airflow provider (`pip install "tensorust[airflow]"`): `tensorust` connection type registered through the
  `apache_airflow_provider` entry point, `TensorustHook`, `TensorustScreenOperator` (screen vendor and customer
  lists, 25 per call, optional `fail_on_hit` / `fail_on_review`) and `TensorustLLMPriceOperator`.
- Dagster resource (`pip install "tensorust[dagster]"`): `tensorust.dagster.TensorustResource` with `screen_names`,
  `llm_price`, `llm_prices` and `route`.

## 0.2.2 - 2026-12-14

- Agent tools `tensorust_route_model` and `tensorust_check_grounding` (Spend Router), available through
  `openai_tools`, `anthropic_tools` and the LangChain, LlamaIndex and CrewAI integrations.

## 0.2.1 - 2026-12-14

- Regenerated from the live specs: `Prices.price_badge` and `Prices.price_embed` (embeddable price badge and card),
  `PriceRow` `note` and `scheduled`, `UAS.get_health` returns `ok` and `version`, feed `as_of` needs `name` or
  `record_id`, `ScreenResult.lists_pulled`.

## 0.2.0 - 2026-12-14

- Typed clients for every Tensorust paid API, generated from each service's OpenAPI 3.1 spec
  (`scripts/generate.py`, specs in `specs/`) and checked against production:
  - `tensorust.feed.Feed`: US restricted-parties screening (https://feed.tensorust.com/openapi.json): screen,
    batch, exposure, as-of evidence, change feed, history, watchlist, alerts, geofence lists, signed
    "screened by Tensorust" badges (`badge_issue`, `badge_verify`).
  - `tensorust.prices.Prices`: llm-prices Pro (https://prices.tensorust.com/openapi.json).
  - `tensorust.uas.UAS`: drone Remote ID, airspace, MISB analyze/repair, flights, incidents, zones, alerts, CoT.
  - `tensorust.sbom.SBOM`, `tensorust.budget.Budget`, `tensorust.fin.Fin`, `tensorust.scout.Scout`: Tensorust Pro
    (https://sbom.tensorust.com/openapi.json), including signed SBOM attestation badges.
  - Responses are `TypedDict`s (`total=False`); keys from `TENSORUST_<PRODUCT>_API_KEY` or `TENSORUST_API_KEY`.
- `tensorust.tools`: the APIs as agent tools: `openai_tools()` (Chat Completions or Responses API),
  `anthropic_tools()`, and `call_tool()` to run what the model asked for (errors come back as data with a link
  to get a key).
- `tensorust.integrations.langchain`, `.llamaindex`, `.crewai`: native tools for each framework
  (extras `tensorust[langchain]`, `tensorust[llamaindex]`, `tensorust[crewai]`).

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
