from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from krx_ai_trader.config import load_shadow_config
from krx_ai_trader.shadow.service import (
    ShadowStateStore,
    doctor,
    load_env_file,
    read_status,
    run_service,
)
from krx_ai_trader.shadow.web import render_dashboard


def _write_config(
    path: Path,
    *,
    mode: str = "bootstrap_only",
    slack_enabled: bool = False,
) -> Path:
    path.write_text(
        "\n".join(
            [
                "shadow:",
                f"  mode: {mode}",
                "  heartbeat_interval_seconds: 5",
                "  sqlite_busy_timeout_ms: 1000",
                "  slack:",
                f"    enabled: {str(slack_enabled).lower()}",
                "    webhook_env: KRX_SLACK_WEBHOOK_URL",
                "    notify_on_start: true",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return path


def test_shadow_config_hard_rejects_broker_modes(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path / "shadow.yaml", mode="kis_virtual")

    with pytest.raises(ValueError, match="bootstrap_only"):
        load_shadow_config(config_path)


def test_env_file_parser_does_not_mutate_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("KRX_SLACK_WEBHOOK_URL", raising=False)
    env_path = tmp_path / "shadow.env"
    env_path.write_text(
        "# local secret\nexport KRX_SLACK_WEBHOOK_URL='https://hooks.slack.com/services/a/b/c'\n",
        encoding="utf-8",
    )

    values = load_env_file(env_path)

    assert values["KRX_SLACK_WEBHOOK_URL"].endswith("/a/b/c")
    assert "KRX_SLACK_WEBHOOK_URL" not in __import__("os").environ


def test_run_once_writes_safe_heartbeat_and_wal_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("KRX_EXECUTION_MODE", raising=False)
    config_path = _write_config(tmp_path / "shadow.yaml")
    state_dir = tmp_path / "state"

    result = run_service(
        config_path=config_path,
        env_file=None,
        state_dir=state_dir,
        once=True,
    )

    assert result["mode"] == "bootstrap_only"
    assert result["trading_enabled"] is False
    assert result["broker_calls_enabled"] is False
    assert read_status(state_dir)["healthy"] is True
    connection = sqlite3.connect(state_dir / "shadow.sqlite3")
    try:
        assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        heartbeat = connection.execute(
            "SELECT mode, trading_enabled FROM heartbeats"
        ).fetchone()
    finally:
        connection.close()
    assert heartbeat == ("bootstrap_only", 0)


def test_doctor_rejects_conflicting_execution_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("KRX_EXECUTION_MODE", "kis_virtual")
    config_path = _write_config(tmp_path / "shadow.yaml")

    result = doctor(
        config_path=config_path,
        env_file=None,
        state_dir=tmp_path / "state",
    )

    assert result["ok"] is False
    assert result["trading_enabled"] is False
    assert any("conflicts" in error for error in result["errors"])


def test_doctor_rejects_world_readable_secret_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("KRX_EXECUTION_MODE", raising=False)
    config_path = _write_config(tmp_path / "shadow.yaml")
    env_path = tmp_path / "shadow.env"
    env_path.write_text("KRX_SLACK_WEBHOOK_URL=\n", encoding="utf-8")
    env_path.chmod(0o644)

    result = doctor(
        config_path=config_path,
        env_file=env_path,
        state_dir=tmp_path / "state",
    )

    assert result["ok"] is False
    assert any("group/others" in error for error in result["errors"])


def test_service_rejects_world_readable_secret_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("KRX_EXECUTION_MODE", raising=False)
    config_path = _write_config(tmp_path / "shadow.yaml")
    env_path = tmp_path / "shadow.env"
    env_path.write_text("KRX_SLACK_WEBHOOK_URL=\n", encoding="utf-8")
    env_path.chmod(0o644)

    with pytest.raises(PermissionError, match="group/others"):
        run_service(
            config_path=config_path,
            env_file=env_path,
            state_dir=tmp_path / "state",
            once=True,
        )


def test_slack_outbox_is_idempotent_and_marks_delivery(tmp_path: Path) -> None:
    store = ShadowStateStore(tmp_path / "shadow.sqlite3")
    store.initialize()
    assert store.enqueue_notification(event_key="event-1", text="hello") is True
    assert store.enqueue_notification(event_key="event-1", text="hello") is False

    calls: list[dict[str, object]] = []

    class Response:
        status_code = 200
        headers: dict[str, str] = {}

    def fake_post(
        _url: str,
        *,
        json: dict[str, object],
        timeout: int,
    ) -> Response:
        calls.append({"json": json, "timeout": timeout})
        return Response()

    sent, failed = store.deliver_pending(
        webhook_url="https://hooks.slack.com/services/a/b/c",
        post=fake_post,
    )

    assert (sent, failed) == (1, 0)
    assert calls == [{"json": {"text": "hello"}, "timeout": 10}]
    with store.connect() as connection:
        row = connection.execute(
            "SELECT status, attempt_count FROM notification_outbox"
        ).fetchone()
    assert tuple(row) == ("SENT", 1)


def test_dashboard_escapes_status_payload() -> None:
    document = render_dashboard(
        {
            "state": "<script>alert(1)</script>",
            "healthy": False,
            "trading_enabled": False,
        }
    )

    assert "<script>" not in document
    assert "&lt;script&gt;" in document
    payload = document.split("<pre>", 1)[1].split("</pre>", 1)[0]
    json.loads(
        payload.replace("&quot;", '"')
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&#x27;", "'")
    )


def test_shadow_cli_does_not_import_research_or_broker_modules() -> None:
    script = """
import json
import sys
import krx_ai_trader.cli
blocked = [
    name for name in (
        "krx_ai_trader.research",
        "krx_ai_trader.strategies.rules",
        "krx_ai_trader.execution.kis_paper",
    )
    if name in sys.modules
]
print(json.dumps(blocked))
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(result.stdout) == []
