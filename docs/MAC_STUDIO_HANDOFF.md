# Mac Studio handoff

This runbook hands the repository to a dedicated, always-on Mac Studio. The
installer deploys a safe `bootstrap_only` worker and a read-only localhost
dashboard. It does not place real or virtual KIS orders.

## 1. Clone

Open Terminal on the Mac Studio:

```bash
mkdir -p ~/Projects
cd ~/Projects
git clone git@github.com:hypark5540/ai-stock-trading.git
cd ai-stock-trading
```

The SSH clone requires the Mac Studio's GitHub SSH key to be configured. Keep the
repository free of operational secrets. The target GitHub repository is currently
public, so treat every committed file and git-history object as public.

## 2. One-click install

In Finder, open the cloned `ai-stock-trading` folder and double-click:

```text
Install-Mac-Studio.command
```

The installer:

- finds `uv`, or installs it with the official uv installer when it is absent;
- installs the pinned uv-managed Python 3.12 runtime;
- syncs the locked Python environment;
- runs the safe shadow doctor;
- creates persistent configuration, state, and logs under
  `~/Library/Application Support/KRXAITrader`;
- installs and reloads two user LaunchAgents;
- starts the bootstrap worker and the localhost dashboard.

This is idempotent: rerun the same file to update or repair the installation.
The LaunchAgents point to the clone and its `.venv`, so do not move or delete the
repository after installation. The installer preserves an existing runtime
configuration and state instead of overwriting them.

If automatic uv installation is not wanted, run the terminal installer with
`KRX_INSTALL_UV=0`. If uv is installed in a nonstandard location, provide its
absolute path as `KRX_UV_BIN`.

## 3. Terminal install alternative

```bash
cd ~/Projects/ai-stock-trading
./scripts/install_mac_studio.sh
```

Examples:

```bash
KRX_INSTALL_UV=0 ./scripts/install_mac_studio.sh
KRX_UV_BIN="$HOME/.local/bin/uv" ./scripts/install_mac_studio.sh
```

Do not run the installer with `sudo`. These are per-user LaunchAgents and should run
as the dedicated logged-in trading user, not as root.

## 4. Runtime layout

```text
~/Library/Application Support/KRXAITrader/
├── config/
│   ├── shadow.yaml              non-secret bootstrap configuration
│   └── shadow.env               local secrets, permission 0600
├── logs/
│   ├── shadow.out.log
│   ├── shadow.err.log
│   ├── dashboard.out.log
│   └── dashboard.err.log
└── state/                       SQLite WAL, process lock, atomic status JSON

~/Library/LaunchAgents/
├── com.hypark5540.krx-shadow.plist
└── com.hypark5540.krx-dashboard.plist
```

The copied `shadow.yaml` must retain:

```yaml
shadow:
  mode: bootstrap_only
```

Do not invent or enable a different mode in this handoff.

## 5. Slack secret

Slack is optional. The only supported secret key is:

```text
KRX_SLACK_WEBHOOK_URL
```

Put the value in:

```text
~/Library/Application Support/KRXAITrader/config/shadow.env
```

Never paste the webhook into `shadow.yaml`, either plist, a command line, a GitHub
issue, or a Codex prompt. The file must remain permission `0600`. Configuration
uses `slack.webhook_env` to name the variable and `slack.enabled` to enable delivery.
If Slack is enabled but the environment variable is missing, `shadow doctor` should
fail rather than silently pretending delivery works.

To opt in, change only the installed YAML's Slack switch:

```yaml
shadow:
  slack:
    enabled: true
```

After editing the env file, restart the worker:

```bash
launchctl kickstart -k \
  "gui/$(id -u)/com.hypark5540.krx-shadow"
```

Do not print or attach the env file while debugging. Use the doctor and redacted
logs.

## 6. Verify installation

Check both jobs:

```bash
launchctl print "gui/$(id -u)/com.hypark5540.krx-shadow"
launchctl print "gui/$(id -u)/com.hypark5540.krx-dashboard"
```

Check the dashboard:

```bash
curl --fail --silent http://127.0.0.1:8765/healthz
open http://127.0.0.1:8765/
```

Run diagnostics from the clone when investigating a problem:

```bash
cd "$HOME/Projects/ai-stock-trading"
./.venv/bin/python -m krx_ai_trader.cli shadow doctor \
  --config "$HOME/Library/Application Support/KRXAITrader/config/shadow.yaml" \
  --env-file "$HOME/Library/Application Support/KRXAITrader/config/shadow.env" \
  --state-dir "$HOME/Library/Application Support/KRXAITrader/state"

./.venv/bin/python -m krx_ai_trader.cli shadow status \
  --state-dir "$HOME/Library/Application Support/KRXAITrader/state"
```

Expected safety facts are `mode=bootstrap_only` and no KIS/order activity.

## 7. Logs and service control

Follow logs:

```bash
tail -f "$HOME/Library/Application Support/KRXAITrader/logs/shadow.out.log"
tail -f "$HOME/Library/Application Support/KRXAITrader/logs/shadow.err.log"
tail -f "$HOME/Library/Application Support/KRXAITrader/logs/dashboard.out.log"
tail -f "$HOME/Library/Application Support/KRXAITrader/logs/dashboard.err.log"
```

Restart:

```bash
launchctl kickstart -k \
  "gui/$(id -u)/com.hypark5540.krx-shadow"
launchctl kickstart -k \
  "gui/$(id -u)/com.hypark5540.krx-dashboard"
```

Stop:

```bash
launchctl bootout "gui/$(id -u)" \
  "$HOME/Library/LaunchAgents/com.hypark5540.krx-shadow.plist"
launchctl bootout "gui/$(id -u)" \
  "$HOME/Library/LaunchAgents/com.hypark5540.krx-dashboard.plist"
```

Start after a manual stop:

```bash
launchctl bootstrap "gui/$(id -u)" \
  "$HOME/Library/LaunchAgents/com.hypark5540.krx-shadow.plist"
launchctl bootstrap "gui/$(id -u)" \
  "$HOME/Library/LaunchAgents/com.hypark5540.krx-dashboard.plist"
```

Rerunning the installer also re-enables and reloads both jobs.

## 8. Remote dashboard access

The dashboard intentionally listens only on the Mac Studio loopback interface. From
another Mac, use an SSH tunnel:

```bash
ssh -N -L 8765:127.0.0.1:8765 macstudio-user@macstudio-host
```

Then open `http://127.0.0.1:8765/` on that other Mac. Do not change the dashboard
host to `0.0.0.0` merely for convenience; that would expose an unauthenticated
operational surface to the network.

## 9. Update from GitHub

Keep runtime secrets and state outside the clone. To update:

```bash
cd ~/Projects/ai-stock-trading
git status --short
git pull --ff-only
uv sync --all-extras
uv run pytest
uv run ruff check .
./scripts/install_mac_studio.sh
```

If `git status` is not clean, inspect and preserve the Mac Studio's local work before
pulling. Do not reset or overwrite unexplained changes.

## 10. Uninstall

Normal uninstall removes the two LaunchAgents but preserves config, logs, and state:

```bash
cd ~/Projects/ai-stock-trading
./scripts/uninstall_mac_studio.sh
```

Only when the retained runtime data is intentionally no longer needed:

```bash
KRX_PURGE_DATA=1 \
KRX_CONFIRM_PURGE=DELETE_KRX_AI_TRADER_DATA \
./scripts/uninstall_mac_studio.sh
```

The purge form is destructive. Back up the runtime directory first.

## 11. Always-on Mac caveats

- These are **LaunchAgents**, not system LaunchDaemons. They run only after the
  dedicated user logs in and remain tied to that login session.
- FileVault can require a human to unlock the startup disk after a cold boot. Test a
  complete power-off/restart; a successful warm restart is not enough evidence of
  unattended recovery.
- Configure macOS to prevent automatic system sleep while allowing the display to
  sleep. Test that the worker heartbeat advances after the display has been off.
- Enable supported “start up after power failure/power connection” behavior and use
  a UPS if unattended availability matters.
- Keep automatic time synchronization enabled and use the explicit Asia/Seoul
  trading clock in application logic.
- A Mac that has lost power or network cannot send its own Slack failure alert.
  Before relying on alerts, add an external observer for the heartbeat endpoint.
- macOS and Python updates can change paths or permissions. After any OS upgrade,
  rerun the installer, doctor, health check, and a reboot-recovery test.

## 12. Continue with Codex on the Mac Studio

Start Codex from the repository root. A new session should automatically read
`AGENTS.md`. The complete ready-to-paste continuation prompt is committed at
`docs/CODEX_CONTINUATION_PROMPT.md`.

```bash
cat docs/CODEX_CONTINUATION_PROMPT.md
```

If the project memory is already loaded, the short form is:

```text
AGENTS.md와 docs/CODEX_CONTINUATION_PROMPT.md를 기준으로 bootstrap_only
설치·doctor·health를 검증하고, KIS 호출 없이 internal_shadow 1단계를 이어서
진행해줘.
```

Do not copy chat memory, tokens, credentials, or local environment files between
machines. The committed project memory and these runbooks are the handoff.
