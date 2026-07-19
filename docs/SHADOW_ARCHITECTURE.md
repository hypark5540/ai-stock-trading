# Shadow trading architecture

## Decision

Use macOS `launchd` as the process supervisor, a worker for the trading lifecycle, a
read-only localhost dashboard, SQLite in WAL mode for durable state, and Slack as a
one-way notification channel.

The current deliverable is only the operational shell:

```text
LaunchAgent: com.hypark5540.krx-shadow
    └── bootstrap worker (mode=bootstrap_only)
          ├── SQLite WAL heartbeat / health state
          └── idempotent outbox + optional Slack startup notification

LaunchAgent: com.hypark5540.krx-dashboard
    └── HTTP 127.0.0.1:8765
          ├── GET /
          └── GET /healthz
```

It intentionally performs no signal calculation, simulated fill, or KIS call. The
current store contains only bootstrap metadata, heartbeats, and notification-outbox
rows; `status.json` is written atomically for the read-only dashboard. `localhost`
is an observation surface; it is not the process supervisor.

## Safety boundary

The allowed progression is:

```text
bootstrap_only
    │  operational recovery and monitoring proven
    ▼
internal_shadow
    │  actual market data + synthetic orders/fills; zero broker order calls
    ▼
kis_virtual
    │  KIS virtual account only; full reconciliation required
    ▼
minimum 60 KRX sessions of observation
    │
    └── live trading is still out of scope and needs new explicit authorization
```

Mode selection must be fail-closed. An unknown mode, missing account environment,
stale quote, unknown order, reconciliation difference, duplicate service instance,
or corrupted state must stop new decisions. The source tree must contain no
production KIS base URL while this project remains shadow-only.

## Target components

### Worker

The eventual worker should own:

1. KRX session/holiday state and an explicit Asia/Seoul clock.
2. Market-data acquisition and provenance/freshness validation.
3. A frozen strategy/model version and `compute_targets(as_of)` entry point that can
   only see information available at `as_of`.
4. The deterministic risk gate.
5. Either the internal simulated broker or the separately gated KIS virtual adapter.
6. Order/fill/balance reconciliation before any new order decision.
7. Durable state and a transactional Slack outbox.

The existing `run_research()` pipeline in `src/krx_ai_trader/research.py` is a batch
five-year experiment. It should not be rerun as the daily signal service. Extract a
small, frozen, as-of-safe inference boundary instead.

### Dashboard

Keep the dashboard read-only and bound to `127.0.0.1`. It should eventually show:

- service health and last successful market-data timestamp;
- active strategy/model/config/data hashes;
- cash, positions, NAV, drawdown, and benchmark;
- proposed, blocked, accepted, and filled simulated orders;
- reconciliation status and unresolved incidents;
- recent Slack-delivery status.

Do not expose it with `0.0.0.0`. For remote viewing, use an SSH tunnel or an
authenticated private network rather than publishing the port.

### Durable store

SQLite with WAL mode is sufficient for one Mac and one writer. Use schema migrations,
foreign keys, transactions, and uniqueness constraints. The target schema should
separate:

- `strategy_runs`, `decisions`, `target_positions`;
- `market_snapshots` and provenance/freshness records;
- `orders` and `fills`;
- `cash_ledger`, fees, taxes, and corporate actions;
- `positions` and daily `equity_snapshots`;
- `reconciliation_runs` and incidents;
- `notification_outbox`;
- `service_heartbeats`.

Use stable event IDs and uniqueness constraints so restart and retry are safe. Write
the business event and corresponding notification-outbox row in the same
transaction. Back up with SQLite's online backup mechanism, then verify the backup
with an integrity check.

The existing `PaperLedger` in
`src/krx_ai_trader/execution/ledger.py` already demonstrates idempotent order
acceptance, atomic submission claims, acknowledgement handling, and idempotent
fills. Extend or migrate deliberately; do not silently change old ledger semantics.

### Slack

Slack is notification-only in the first operational versions. The webhook URL is
read from the environment variable named by `slack.webhook_env` and must never be
stored in YAML, a plist, git, or logs.

Useful future events are:

- service start/recovery and a missed heartbeat;
- data late/stale and session-calendar mismatch;
- proposed, blocked, simulated, or virtual-account order/fill;
- reconciliation mismatch or unknown order;
- daily NAV, exposure, drawdown, and benchmark summary.

Only critical state changes should page immediately. Deduplicate by event ID and use
bounded retry with backoff. Slack Incoming Webhooks are an at-least-once boundary:
if Slack accepts a request and the process dies before the local `SENT` commit, a
retry can produce a rare duplicate. Include the stable event ID in operational
messages so duplicates can be recognized; do not claim exactly-once delivery. A
dead Mac cannot report its own failure, so production monitoring eventually needs
an external heartbeat observer.

## Daily lifecycle for `internal_shadow`

This is a target schedule, not a claim about the bootstrap implementation:

1. Before the session, validate calendar, clock, data provider, database, config hash,
   and prior-day reconciliation.
2. At the next eligible session open, synthesize fills for the previous close's
   targets using the documented slippage, liquidity, tax, price-limit, and stale-data
   rules.
3. Mark positions for observation during the day without allowing incomplete bars
   into the decision.
4. After the official KRX close is final, seal the market snapshot and calculate
   targets using only that information.
5. Persist decision inputs and hashes before emitting alerts.
6. Reconcile cash, positions, fills, fees, tax, and NAV; publish the end-of-day
   summary through the outbox.

Do not use a weekday-only cron rule. Holidays, exceptional closures, delayed data,
halts, VI, and missing sessions require an exchange-calendar and data-quality gate.

## Current reusable foundations

- Ten deterministic strategies:
  `src/krx_ai_trader/strategies/rules.py`
- Leakage-aware features and next-session execution:
  `src/krx_ai_trader/features.py` and
  `src/krx_ai_trader/backtest/engine.py`
- Durable paper order/fill semantics:
  `src/krx_ai_trader/execution/ledger.py`
- Stale quote, loss, drawdown, exposure, and reconciliation checks:
  `src/krx_ai_trader/risk.py`
- KIS virtual-order acknowledgement adapter:
  `src/krx_ai_trader/execution/kis_paper.py`
- Research promotion gate and artifacts:
  `src/krx_ai_trader/research.py` and
  `src/krx_ai_trader/reporting.py`

## Gaps before `internal_shadow`

- No incremental, frozen, as-of signal API.
- No official point-in-time KRX universe or complete delisting/corporate-action
  history.
- No exchange-session scheduler or catch-up/replay contract.
- No simulated broker with deterministic partial/rejected fills.
- No complete cash, NAV, fee, tax, dividend, and benchmark ledger.
- The bootstrap Slack outbox exists, but no domain-event alerts or external
  dead-host monitor exist yet.
- No atomic research-artifact generation switch.

## Additional gaps before `kis_virtual`

The adapter in `src/krx_ai_trader/execution/kis_paper.py` submits to the virtual
endpoint and stores an acknowledgement, but it is not a complete broker integration.
Before connecting it, add:

- virtual-account balance, open-order, fill, and cancellation queries;
- startup and periodic broker/local reconciliation;
- token lifecycle, rate-limit handling, bounded retries, and circuit breaking;
- explicit handling for ambiguous submissions and unknown orders;
- quote freshness and session-state validation;
- tests proving that the internal mode cannot reach any KIS order method.

The virtual account stage must stop new orders whenever reconciliation is not exact.
An acknowledgement is never treated as a fill.

## Graduation criteria

Before moving from bootstrap to internal shadow:

- clean install, restart, duplicate-launch, network-loss, and full-reboot tests pass;
- dashboard and status remain read-only and secret-safe;
- health and Slack failures do not crash or duplicate the worker.

Before moving from internal shadow to KIS virtual:

- deterministic replay reproduces every decision and synthetic fill;
- no stale/holiday decision, duplicate event, or unresolved ledger difference;
- daily cash + marked positions equals NAV after fees and taxes;
- backup restore and corrupted-state fail-closed tests pass.

Before any discussion beyond KIS virtual:

- at least 60 completed KRX sessions;
- zero unresolved reconciliation or safety incidents;
- net results reported beside a benchmark and all operating costs;
- a new user decision and safety review. Historical backtests alone never satisfy
  this gate.
