from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import signal
import sqlite3
import stat
import threading
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

from krx_ai_trader import __version__
from krx_ai_trader.config import ShadowConfig, load_shadow_config

_ENV_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_SCHEMA_VERSION = "1"


class AlreadyRunningError(RuntimeError):
    """Raised when another shadow supervisor owns the state directory."""


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _iso(value: datetime) -> str:
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def load_env_file(path: str | Path | None) -> dict[str, str]:
    """Load a small KEY=VALUE file without mutating process-wide environment."""

    if path is None:
        return {}
    env_path = Path(path).expanduser()
    if not env_path.exists():
        return {}
    values: dict[str, str] = {}
    for line_number, raw_line in enumerate(
        env_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            raise ValueError(f"Invalid environment file line {line_number}")
        name, value = line.split("=", 1)
        name = name.strip()
        if not _ENV_NAME.fullmatch(name):
            raise ValueError(f"Invalid environment variable on line {line_number}")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        values[name] = value
    return values


def _merged_environment(env_file: str | Path | None) -> dict[str, str]:
    values = load_env_file(env_file)
    for name, value in os.environ.items():
        if value:
            values[name] = value
    return values


def _assert_private_env_file(env_file: str | Path | None) -> None:
    if env_file is None:
        return
    env_path = Path(env_file).expanduser()
    if not env_path.exists():
        return
    permissions = stat.S_IMODE(env_path.stat().st_mode)
    if permissions & 0o077:
        raise PermissionError(
            "env_file must not be readable or writable by group/others"
        )


def _validate_slack_webhook(value: str) -> bool:
    parsed = urlparse(value)
    return (
        parsed.scheme == "https"
        and parsed.hostname in {"hooks.slack.com", "hooks.slack-gov.com"}
        and parsed.path.startswith("/services/")
    )


def _validate_execution_mode(
    environment: Mapping[str, str],
    config: ShadowConfig,
) -> None:
    override = environment.get("KRX_EXECUTION_MODE", "")
    if override and override != config.mode:
        raise ValueError(
            "KRX_EXECUTION_MODE conflicts with the safe bootstrap_only configuration"
        )
    if config.mode != "bootstrap_only":
        raise ValueError("Only bootstrap_only execution mode is supported")


class ShadowStateStore:
    """Single-host state store for heartbeat and durable notification delivery."""

    def __init__(self, path: str | Path, *, busy_timeout_ms: int = 5000) -> None:
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.busy_timeout_ms = busy_timeout_ms

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        connection.execute(f"PRAGMA busy_timeout={self.busy_timeout_ms}")
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA journal_mode=WAL")
        return connection

    def initialize(self) -> None:
        with self.connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS shadow_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS heartbeats (
                    sequence INTEGER PRIMARY KEY,
                    recorded_at_utc TEXT NOT NULL,
                    mode TEXT NOT NULL CHECK (mode = 'bootstrap_only'),
                    trading_enabled INTEGER NOT NULL CHECK (trading_enabled = 0),
                    process_id INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS notification_outbox (
                    event_key TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    status TEXT NOT NULL
                        CHECK (status IN ('PENDING', 'SENT', 'FAILED')),
                    attempt_count INTEGER NOT NULL DEFAULT 0,
                    next_attempt_at_utc TEXT NOT NULL,
                    last_error TEXT,
                    created_at_utc TEXT NOT NULL,
                    sent_at_utc TEXT
                );
                """
            )
            row = connection.execute(
                "SELECT value FROM shadow_meta WHERE key = 'schema_version'"
            ).fetchone()
            if row is not None and row["value"] != _SCHEMA_VERSION:
                raise RuntimeError("Unsupported shadow state schema version")
            connection.execute(
                """
                INSERT INTO shadow_meta(key, value) VALUES('schema_version', ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (_SCHEMA_VERSION,),
            )

    def record_heartbeat(
        self,
        *,
        sequence: int,
        recorded_at: datetime,
        mode: str,
        process_id: int,
    ) -> None:
        with self.connect() as connection:
            connection.execute(
                """
                INSERT INTO heartbeats(
                    sequence, recorded_at_utc, mode, trading_enabled, process_id
                ) VALUES (?, ?, ?, 0, ?)
                ON CONFLICT(sequence) DO UPDATE SET
                    recorded_at_utc = excluded.recorded_at_utc,
                    mode = excluded.mode,
                    trading_enabled = 0,
                    process_id = excluded.process_id
                """,
                (sequence, _iso(recorded_at), mode, process_id),
            )

    def next_sequence(self) -> int:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT COALESCE(MAX(sequence), 0) + 1 AS value FROM heartbeats"
            ).fetchone()
        return int(row["value"])

    def enqueue_notification(
        self,
        *,
        event_key: str,
        text: str,
        created_at: datetime | None = None,
    ) -> bool:
        now = created_at or _utc_now()
        payload = json.dumps({"text": text}, ensure_ascii=False, sort_keys=True)
        with self.connect() as connection:
            cursor = connection.execute(
                """
                INSERT OR IGNORE INTO notification_outbox(
                    event_key, payload_json, status, next_attempt_at_utc, created_at_utc
                ) VALUES (?, ?, 'PENDING', ?, ?)
                """,
                (event_key, payload, _iso(now), _iso(now)),
            )
        return cursor.rowcount == 1

    def deliver_pending(
        self,
        *,
        webhook_url: str,
        post: Callable[..., Any] = requests.post,
        now: datetime | None = None,
        limit: int = 10,
    ) -> tuple[int, int]:
        current = now or _utc_now()
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT event_key, payload_json, attempt_count
                FROM notification_outbox
                WHERE status IN ('PENDING', 'FAILED') AND next_attempt_at_utc <= ?
                ORDER BY created_at_utc, event_key
                LIMIT ?
                """,
                (_iso(current), limit),
            ).fetchall()

        sent = 0
        failed = 0
        for row in rows:
            status_code: int | None = None
            retry_after: int | None = None
            error_name: str | None = None
            try:
                response = post(
                    webhook_url,
                    json=json.loads(row["payload_json"]),
                    timeout=10,
                )
                status_code = int(response.status_code)
                if status_code == 429:
                    raw_retry = response.headers.get("Retry-After", "60")
                    retry_after = max(1, min(int(raw_retry), 3600))
                elif status_code != 200:
                    error_name = f"http_{status_code}"
            except (requests.RequestException, ValueError, TypeError) as exc:
                error_name = type(exc).__name__

            if status_code == 200:
                with self.connect() as connection:
                    connection.execute(
                        """
                        UPDATE notification_outbox
                        SET status = 'SENT', attempt_count = attempt_count + 1,
                            sent_at_utc = ?, last_error = NULL
                        WHERE event_key = ?
                        """,
                        (_iso(current), row["event_key"]),
                    )
                sent += 1
                continue

            failed += 1
            attempt = int(row["attempt_count"]) + 1
            delay_seconds = retry_after or min(2**attempt * 15, 3600)
            next_attempt = current + timedelta(seconds=delay_seconds)
            with self.connect() as connection:
                connection.execute(
                    """
                    UPDATE notification_outbox
                    SET status = 'FAILED', attempt_count = ?,
                        next_attempt_at_utc = ?, last_error = ?
                    WHERE event_key = ?
                    """,
                    (
                        attempt,
                        _iso(next_attempt),
                        error_name or f"http_{status_code or 'unknown'}",
                        row["event_key"],
                    ),
                )
        return sent, failed


class _ProcessLock:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._handle: Any | None = None

    def __enter__(self) -> _ProcessLock:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self._handle.close()
            self._handle = None
            raise AlreadyRunningError(
                f"Another shadow supervisor owns {self.path.parent}"
            ) from exc
        self._handle.seek(0)
        self._handle.truncate()
        self._handle.write(f"{os.getpid()}\n")
        self._handle.flush()
        return self

    def __exit__(self, *_: object) -> None:
        if self._handle is not None:
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
            self._handle.close()
            self._handle = None


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _config_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_status(state_dir: str | Path) -> dict[str, Any]:
    status_path = Path(state_dir).expanduser() / "status.json"
    if not status_path.exists():
        return {
            "service": "krx-shadow",
            "healthy": False,
            "state": "NOT_STARTED",
            "trading_enabled": False,
        }
    payload = json.loads(status_path.read_text(encoding="utf-8"))
    recorded = datetime.fromisoformat(
        str(payload["last_heartbeat_utc"]).replace("Z", "+00:00")
    )
    maximum_age = max(int(payload["heartbeat_interval_seconds"]) * 3, 30)
    payload["heartbeat_age_seconds"] = max(
        0, int((_utc_now() - recorded).total_seconds())
    )
    payload["healthy"] = payload["heartbeat_age_seconds"] <= maximum_age
    return payload


def doctor(
    *,
    config_path: str | Path,
    env_file: str | Path | None,
    state_dir: str | Path,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    errors: list[str] = []
    warnings: list[str] = []
    config_file = Path(config_path).expanduser().resolve()
    state_path = Path(state_dir).expanduser().resolve()

    try:
        config = load_shadow_config(config_file)
        checks.append({"name": "config", "ok": True, "mode": config.mode})
    except (OSError, TypeError, ValueError) as exc:
        return {
            "ok": False,
            "trading_enabled": False,
            "checks": [{"name": "config", "ok": False}],
            "errors": [str(exc)],
            "warnings": [],
        }

    try:
        state_path.mkdir(parents=True, exist_ok=True)
        probe = state_path / f".write-test-{os.getpid()}"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        store = ShadowStateStore(
            state_path / "shadow.sqlite3",
            busy_timeout_ms=config.sqlite_busy_timeout_ms,
        )
        store.initialize()
        checks.append({"name": "state_store", "ok": True, "path": str(state_path)})
    except (OSError, sqlite3.Error, RuntimeError) as exc:
        errors.append(f"state_store: {type(exc).__name__}")
        checks.append({"name": "state_store", "ok": False})

    env_path = Path(env_file).expanduser() if env_file is not None else None
    if env_path is not None and env_path.exists():
        permissions = stat.S_IMODE(env_path.stat().st_mode)
        try:
            _assert_private_env_file(env_path)
            secure = True
        except PermissionError as exc:
            secure = False
            errors.append(str(exc))
        checks.append(
            {
                "name": "env_file_permissions",
                "ok": secure,
                "mode": oct(permissions),
            }
        )
    elif env_path is not None:
        warnings.append("env_file does not exist; optional integrations remain disabled")

    try:
        environment = _merged_environment(env_file)
        checks.append({"name": "env_file_parse", "ok": True})
    except (OSError, ValueError) as exc:
        environment = dict(os.environ)
        errors.append(f"env_file: {type(exc).__name__}")
        checks.append({"name": "env_file_parse", "ok": False})
    try:
        _validate_execution_mode(environment, config)
        checks.append(
            {
                "name": "execution_mode",
                "ok": True,
                "value": config.mode,
            }
        )
    except ValueError as exc:
        errors.append(str(exc))
        checks.append({"name": "execution_mode", "ok": False})
    webhook = environment.get(config.slack.webhook_env, "")
    if config.slack.enabled:
        valid = _validate_slack_webhook(webhook)
        checks.append({"name": "slack_webhook", "ok": valid})
        if not valid:
            errors.append(
                f"Slack is enabled but {config.slack.webhook_env} is missing or invalid"
            )
    else:
        checks.append({"name": "slack_webhook", "ok": True, "enabled": False})

    checks.append(
        {
            "name": "trading_boundary",
            "ok": config.mode == "bootstrap_only",
            "trading_enabled": False,
            "broker_calls_enabled": False,
        }
    )
    return {
        "ok": not errors,
        "trading_enabled": False,
        "broker_calls_enabled": False,
        "checks": checks,
        "errors": errors,
        "warnings": warnings,
    }


def run_service(
    *,
    config_path: str | Path,
    env_file: str | Path | None,
    state_dir: str | Path,
    once: bool = False,
    stop_event: threading.Event | None = None,
) -> dict[str, Any]:
    config_file = Path(config_path).expanduser().resolve()
    config: ShadowConfig = load_shadow_config(config_file)
    _assert_private_env_file(env_file)
    state_path = Path(state_dir).expanduser().resolve()
    state_path.mkdir(parents=True, exist_ok=True)
    store = ShadowStateStore(
        state_path / "shadow.sqlite3",
        busy_timeout_ms=config.sqlite_busy_timeout_ms,
    )
    store.initialize()
    environment = _merged_environment(env_file)
    _validate_execution_mode(environment, config)
    webhook = environment.get(config.slack.webhook_env, "")
    if config.slack.enabled and not _validate_slack_webhook(webhook):
        raise ValueError(
            f"Slack is enabled but {config.slack.webhook_env} is missing or invalid"
        )

    started_at = _utc_now()
    loaded_config_sha256 = _config_digest(config_file)
    process_stop = stop_event or threading.Event()
    if stop_event is None:
        previous_handlers: dict[int, Any] = {}

        def request_stop(_signum: int, _frame: Any) -> None:
            process_stop.set()

        for signum in (signal.SIGTERM, signal.SIGINT):
            previous_handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, request_stop)
    else:
        previous_handlers = {}

    last_status: dict[str, Any] = {}
    try:
        with _ProcessLock(state_path / "shadow.lock"):
            if config.slack.enabled and config.slack.notify_on_start:
                store.enqueue_notification(
                    event_key=f"service-start:{_iso(started_at)}",
                    text=(
                        ":white_check_mark: KRX shadow supervisor started "
                        "(bootstrap_only, trading disabled)"
                    ),
                    created_at=started_at,
                )
            while not process_stop.is_set():
                heartbeat_at = _utc_now()
                sequence = store.next_sequence()
                store.record_heartbeat(
                    sequence=sequence,
                    recorded_at=heartbeat_at,
                    mode=config.mode,
                    process_id=os.getpid(),
                )
                if config.slack.enabled:
                    store.deliver_pending(webhook_url=webhook, now=heartbeat_at)
                last_status = {
                    "service": "krx-shadow",
                    "version": __version__,
                    "state": "RUNNING",
                    "mode": config.mode,
                    "trading_enabled": False,
                    "broker_calls_enabled": False,
                    "process_id": os.getpid(),
                    "started_at_utc": _iso(started_at),
                    "last_heartbeat_utc": _iso(heartbeat_at),
                    "heartbeat_sequence": sequence,
                    "heartbeat_interval_seconds": config.heartbeat_interval_seconds,
                    "config_sha256": loaded_config_sha256,
                    "state_database": str(store.path),
                    "slack_enabled": config.slack.enabled,
                }
                _atomic_write_json(state_path / "status.json", last_status)
                # status.json and SQLite hold every heartbeat. Keep launchd logs
                # bounded enough for unattended hosts by logging only hourly.
                log_every = max(1, 3600 // config.heartbeat_interval_seconds)
                if once or sequence == 1 or sequence % log_every == 0:
                    print(
                        json.dumps(
                            {
                                "event": "shadow_heartbeat",
                                "mode": config.mode,
                                "sequence": sequence,
                                "trading_enabled": False,
                                "recorded_at_utc": _iso(heartbeat_at),
                            },
                            sort_keys=True,
                        ),
                        flush=True,
                    )
                if once:
                    break
                process_stop.wait(config.heartbeat_interval_seconds)
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)
    return last_status
