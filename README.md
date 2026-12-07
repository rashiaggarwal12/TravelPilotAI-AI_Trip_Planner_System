# TravelPilot AI

**An AI travel agent that checks its own plans and keeps watching them until you travel.**

Most AI trip planners generate an itinerary once and stop. TravelPilot treats
the plan as something that has to be *correct* and stay correct:

1. **Plan.** Three specialist agents (budget, logistics, experience) research
   the trip with tools such as web search, RAG over a travel corpus, weather,
   currency and an ML cost model. A synthesizer then turns their work into a
   structured, day-by-day plan.
2. **Verify and repair.** 17 code checks test every plan: the budget adds up,
   stops don't overlap, there is time to travel between them, days stay within
   sane hours, and so on. Fixes with one right answer are made in code; the rest
   go back to the LLM with the exact violations, in a bounded loop.
3. **Monitor.** Saved trips are re-checked against live weather forecasts and
   exchange rates. Rain on a day full of outdoor stops, or a currency swing that
   breaks the budget, becomes an alert.
4. **Propose, then wait for a human.** Each alert gets a proposed fix: swap two
   days, exchange an outdoor stop for an indoor one, or re-price the trip, with an
   LLM re-plan only when code can't find one. A fix is offered only if it passes
   the same checks *and* actually clears the problem. Nothing changes until you
   approve it.

Everything runs on free tiers: open-weight models on Groq, plus keyless
weather and exchange-rate APIs.

## Results

Measured on small, hand-built eval sets; see [eval/](eval/) for every script.

| What | Result |
|---|---|
| Plans passing every hard check | **31.6% → 68.4%** (first draft → after verify/repair; 19 live plans) |
| Errors per plan after repair | **−60%** |
| Rain days with outdoor plans detected (63 replayed incidents) | precision **0.97**, recall **0.91** |
| Alerts per incident (no duplicates, escalation and clearing caught) | **1.0** |
| Rain incidents fixed by code alone, no LLM | **82.5%**, all passing the checks |
| Remaining incidents fixed by an LLM re-plan | **10 / 11** with one feedback retry (6 / 11 without) |
| Currency alerts: correct alert / no-alert decisions | **100%** (72 cases: 18 plans × 4 rate moves) |
| Outdoor-stop classifier vs 248 hand labels | precision **0.93**, recall **0.72** |

The offline metrics are a **CI gate** ([eval/gate_thresholds.yaml](eval/gate_thresholds.yaml)):
a change that makes any of them worse fails the build.

## Architecture

```
                 ┌──────────── /query ─────────────┐
 question ──►  budget ─► logistics ─► experience ─► synthesizer
                 (each agent has its own tools)          │
                                                         ▼
                                     verify ──► repair (code fixes, then LLM patch)
                                       ▲            │      bounded, best plan kept
                                       └────────────┘
                                                         │ plan + verification report
                                                         ▼
                                               saved trip (optional)
                                                         │
     ┌──────────────────── monitor (scheduled or on demand) ───────────────────┐
     │ Open-Meteo forecast + live FX ──► detectors ──► alert (deduped,         │
     │                                                 escalated, cleared)     │
     │                     proposal: day swap │ stop exchange │ re-price │ LLM │
     │                     gate: no new errors AND the alert no longer fires   │
     └────────────────────────────────► human approves / rejects ─────────────┘
                                         (plan version bump; stale proposals refused)
```

| Area | Where |
|---|---|
| Multi-agent workflow (LangGraph) | [agent/](agent/) |
| Checks, code fixes, LLM patches | [verification/](verification/) |
| Monitoring: signals, detectors, re-planner, notifier | [monitoring/](monitoring/) |
| ML cost model and destination recommender (scikit-learn) | [ml/](ml/) |
| RAG index (Chroma) and grounded place search | [rag/](rag/), [utils/](utils/) |
| API (FastAPI) | [main.py](main.py), [routers/](routers/) |
| UI (Streamlit) | [streamlit_app.py](streamlit_app.py), [components/](components/) |
| Per-request tracing: nodes, LLM calls, tokens, tools | [observability/](observability/) |
| Evals and the CI gate | [eval/](eval/) |

**Engineering notes**

- **Prompt size:** the synthesizer's prompt has a token budget. Specialist
  notes are compacted, then compressed, then truncated to fit the free tier's
  8k-tokens-per-minute limit.
- **Broken model output:** truncated or slightly malformed structured output
  from the model is recovered when it is safe to do so, and refused when it is not.
- **Storage:** runtime state uses Postgres when `DATABASE_URL` is set, and
  SQLite with zero setup otherwise. The test suite runs on both.
- **Tracing:** every `/query` stores a trace, so you can see where a plan's
  time and tokens went (`GET /traces/{id}`).

## Run it

**Requirements:** Python 3.12 and [uv](https://docs.astral.sh/uv/). You'll need free API keys for
[Groq](https://console.groq.com), [Tavily](https://tavily.com),
[OpenWeather](https://openweathermap.org/api) and [ExchangeRate-API](https://www.exchangerate-api.com).

```bash
cp .env.example .env              # fill in the keys
uv sync
uv run python -m rag.build_index  # one-time: build the vector index

uv run uvicorn main:app --port 8000                 # API, docs at http://localhost:8000/docs
uv run streamlit run streamlit_app.py               # UI at http://localhost:8501
```

To try monitoring, tick **Monitor this trip** with a start date within the
next two weeks (the forecast window), then press **Run monitor now** in the
Trip Monitor panel. To run the monitor on a schedule inside the API, set
`MONITORING_ENABLED=true`.

**With Docker (Postgres, API with the monitor on, and UI):**

```bash
cp .env.example .env
docker compose up --build
```

A full plan takes about 1–2 minutes on Groq's free tier, which also caps you
at a handful of plans per day.

### Configuration

Set these in `.env` (see [.env.example](.env.example)):

| Variable | Needed for |
|---|---|
| `GROQ_API_KEY` | all LLM calls (required) |
| `TAVILY_API_KEY` | web search when the RAG corpus doesn't cover a place |
| `OPENWEATHERMAP_API_KEY` | the weather in generated plans |
| `EXCHANGE_RATE_API_KEY` | the planner's currency tool (the monitor uses a keyless API) |
| `DATABASE_URL` | optional: Postgres for runtime state (SQLite files otherwise) |
| `MONITORING_ENABLED` | optional: run the monitor on a schedule inside the API |
| `OPS_WEBHOOK_URL` | optional: also POST alerts and proposals to a webhook (e.g. Slack) |
| `BACKEND_BASE_URL` | the UI's API address (default `http://localhost:8000`) |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY` | optional: also send traces to LangSmith |

**Local files created on first run (all git-ignored):**
- `checkpoints.sqlite`: conversation memory
- `monitoring/ops.sqlite`: monitored trips, alerts and proposals
- `observability/traces.sqlite`: request traces
- `rag/chroma_db/`: the vector index
- `logs/`: application logs

Delete them to start fresh.

## Tests and evals

```bash
uv run pytest -q                    # unit + integration tests (LLMs and APIs mocked)
uv run python scripts/test_postgres.py   # same suite on an embedded Postgres
uv run python -m eval.gate          # offline quality gate, as run in CI
uv run python -m eval.monitoring_eval    # full monitoring replay report
uv run python -m eval.verification_eval  # live plan eval (uses Groq quota; resumable)
```

CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs the tests on SQLite and
Postgres, runs the eval gate, and builds the Docker image.

## Limitations

- **Small eval sets.** The numbers come from 19–20 plans and a few hundred
  labelled stops, and the LLM results are single runs.
- **The outdoor/indoor classifier uses keywords.** It misses many temples,
  castles and viewpoints (recall 0.72) and treats activities it doesn't
  recognise as outdoor. A held-out label sheet
  ([eval/data/heldout_labels.csv](eval/data/heldout_labels.csv)) is set aside
  for tuning it without fitting to the test labels.
- **Travel time is a fixed 10-minute minimum between stops.** There is no
  routing service yet; the verifier accepts one through a hook.
