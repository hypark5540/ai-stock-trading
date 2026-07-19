# Project memory for Codex

This repository is a Korean-equity research and **shadow-trading** project. Read
`docs/MAC_STUDIO_HANDOFF.md` and `docs/SHADOW_ARCHITECTURE.md` before changing the
runtime or deployment.

## Safety invariant

- The only operational mode currently allowed is `bootstrap_only`.
- The installed service must not submit any KIS real or virtual order. The existing
  KIS virtual-account adapter is library code and is not connected to the shadow
  service.
- Do not add a production KIS host, a `live` mode, or an order path without a new,
  explicit user request and a separate safety review.
- Never commit KIS credentials, Slack webhook URLs, account numbers, tokens, `.env`
  files, or credential-bearing logs. Redact them from diagnostics.
- Research output is not investment advice. Preserve the `t` close to `t+1` open
  timing rule and do not present backtests as guaranteed performance.

## Current capabilities

- Five-year dual-source daily OHLCV research with quality gates, ten deterministic
  strategies, a rule ensemble, walk-forward ML, next-session-open backtests, and
  cost/liquidity constraints.
- A durable SQLite paper order/fill ledger with idempotency, plus a deterministic
  risk gate. These are not yet a complete portfolio/reconciliation service.
- A KIS **virtual-account-only** submission adapter. It records an acknowledgement,
  not a fill, and is deliberately unused by the installed bootstrap service.
- Mac Studio bootstrap runtime:
  - `krx-ai-trader shadow run`
  - `krx-ai-trader shadow doctor`
  - `krx-ai-trader shadow status`
  - `krx-ai-trader shadow dashboard`
- Two user LaunchAgents keep the bootstrap worker and the localhost dashboard
  running. The dashboard binds to `127.0.0.1:8765`.
- The bootstrap worker records health/heartbeat state and can send an optional Slack
  startup notification. It does **not** calculate signals or simulate trades yet.

The current historical dataset is `share_with_caveats`: it is not an official KRX
point-in-time universe, and the ML promotion gate is rejected until new untouched
shadow observations exist.

## Repository map

- `src/krx_ai_trader/research.py`: batch research orchestration
- `src/krx_ai_trader/strategies/`: ten rule strategies
- `src/krx_ai_trader/execution/ledger.py`: idempotent paper order/fill ledger
- `src/krx_ai_trader/execution/kis_paper.py`: isolated KIS virtual adapter
- `src/krx_ai_trader/risk.py`: deterministic pre-trade risk gate
- `src/krx_ai_trader/shadow/`: bootstrap worker, status, doctor, and dashboard
- `configs/shadow.yaml`: safe bootstrap configuration
- `Install-Mac-Studio.command`: Finder double-click installer
- `scripts/install_mac_studio.sh`: terminal installer
- `scripts/uninstall_mac_studio.sh`: LaunchAgent uninstaller
- `ops/`: LaunchAgent templates
- `docs/MAC_STUDIO_HANDOFF.md`: installation and operations runbook
- `docs/SHADOW_ARCHITECTURE.md`: target architecture and graduation gates

Runtime files are outside the repository:

```text
~/Library/Application Support/KRXAITrader/
├── config/shadow.yaml
├── config/shadow.env
├── logs/
└── state/
```

## Mac Studio handoff checkpoint

- Handoff date: 2026-07-19 (Asia/Seoul).
- Public GitHub remote (`PUBLIC` visibility):
  `git@github.com:hypark5540/ai-stock-trading.git`.
- Initial operational baseline: commit `f6822c7`.
- A new Mac Studio session must verify the installed `bootstrap_only` service before
  implementing trading-domain behavior.
- The next authorized engineering scope is `internal_shadow`: market data plus
  synthetic decisions/fills with zero KIS order calls. `kis_virtual` and live
  trading remain unauthorized.
- Use `docs/CODEX_CONTINUATION_PROMPT.md` as the ready-to-paste first prompt for a
  new Codex terminal session.

## Start every Mac Studio session here

```bash
cd /path/to/ai-stock-trading
git status --short
git log -1 --oneline
uv sync --all-extras
uv run pytest
uv run ruff check .
./scripts/install_mac_studio.sh
```

Then verify:

```bash
launchctl print "gui/$(id -u)/com.hypark5540.krx-shadow"
launchctl print "gui/$(id -u)/com.hypark5540.krx-dashboard"
curl --fail --silent http://127.0.0.1:8765/healthz
```

Do not print `shadow.env`. Use `shadow doctor` for secret-safe diagnostics.

## Exact next priorities

1. Prove the bootstrap survives restart, duplicate launch, temporary network loss,
   Slack failure, and a full Mac reboot without creating duplicate events.
2. Add an exchange-calendar-aware daily scheduler and immutable decision records.
3. Add an `internal_shadow` simulated broker, cash/NAV/fee/tax accounting, and
   deterministic next-session-open fills. It must make zero KIS order calls.
4. Add data freshness/provenance gates, extend the bootstrap Slack outbox to domain
   events, and add reconciliation, backups, and reproducible decision hashes.
5. Only after internal shadow is stable, implement a separately gated `kis_virtual`
   mode with order/fill/balance reconciliation and unknown-order shutdown.
6. Observe at least 60 KRX trading sessions before discussing any canary. Live
   trading remains out of scope and requires fresh explicit authorization.

## Definition of done

For the Mac handoff, done means a clean clone installs through the `.command` file,
both LaunchAgents are loaded, `/healthz` succeeds, optional Slack notification works
without storing its secret in git, reboot recovery is demonstrated, and uninstall
preserves config/state by default.

For an internal-shadow release, done additionally means every decision is
replayable from versioned inputs, no stale/holiday data can trade, simulated cash
and positions reconcile exactly, duplicate decisions/fills and outbox event IDs are
impossible, downstream Slack duplicates are identifiable, daily net NAV is
benchmarked, and 60 KRX sessions complete without an unresolved reconciliation or
risk incident.
