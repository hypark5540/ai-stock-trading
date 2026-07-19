from __future__ import annotations

import html
import ipaddress
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from krx_ai_trader.shadow.service import read_status


def _is_loopback_host(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def render_dashboard(status: dict[str, Any]) -> str:
    payload = html.escape(json.dumps(status, ensure_ascii=False, indent=2))
    state = html.escape(str(status.get("state", "UNKNOWN")))
    health = "healthy" if status.get("healthy") else "not healthy"
    return f"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <meta http-equiv="refresh" content="30">
  <title>KRX Shadow Status</title>
  <style>
    body {{ margin: 2rem auto; max-width: 56rem; padding: 0 1rem;
            font: 16px/1.55 -apple-system, BlinkMacSystemFont, sans-serif;
            color: #172033; background: #f5f7fb; }}
    main {{ background: white; border: 1px solid #dfe4ec; border-radius: 12px;
            padding: 1.5rem; box-shadow: 0 8px 30px rgba(15,23,42,.06); }}
    .warning {{ color: #8a4b08; }}
    pre {{ overflow: auto; background: #111827; color: #e5e7eb;
           padding: 1rem; border-radius: 8px; }}
  </style>
</head>
<body>
  <main>
    <h1>KRX Shadow: {state}</h1>
    <p>Health: {health}</p>
    <p class="warning">Bootstrap-only mode — trading and broker calls are disabled.</p>
    <pre>{payload}</pre>
  </main>
</body>
</html>
"""


def serve_dashboard(*, state_dir: str | Path, host: str, port: int) -> None:
    if not _is_loopback_host(host):
        raise ValueError("Dashboard host must be loopback (127.0.0.1, ::1, or localhost)")
    if not 1 <= port <= 65535:
        raise ValueError("Dashboard port must be between 1 and 65535")
    state_path = Path(state_dir).expanduser().resolve()

    class Handler(BaseHTTPRequestHandler):
        def _headers(self, content_type: str, content_length: int) -> None:
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(content_length))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; style-src 'unsafe-inline'",
            )

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/healthz":
                status = read_status(state_path)
                body = json.dumps(
                    status, ensure_ascii=False, sort_keys=True
                ).encode("utf-8")
                response_status = (
                    HTTPStatus.OK
                    if status.get("healthy")
                    else HTTPStatus.SERVICE_UNAVAILABLE
                )
                self.send_response(response_status)
                self._headers("application/json; charset=utf-8", len(body))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/":
                body = render_dashboard(read_status(state_path)).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self._headers("text/html; charset=utf-8", len(body))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/favicon.ico":
                self.send_response(HTTPStatus.NO_CONTENT)
                self.end_headers()
                return
            body = b"not found\n"
            self.send_response(HTTPStatus.NOT_FOUND)
            self._headers("text/plain; charset=utf-8", len(body))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            if self.path in {"/", "/healthz", "/favicon.ico"}:
                return
            print(
                json.dumps(
                    {
                        "event": "dashboard_request",
                        "client": self.client_address[0],
                        "message": format % args,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )

    server = ThreadingHTTPServer((host, port), Handler)
    print(
        json.dumps(
            {
                "event": "dashboard_started",
                "url": f"http://{host}:{port}",
                "loopback_only": True,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    server.serve_forever()
