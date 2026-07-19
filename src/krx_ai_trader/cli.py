from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from importlib import resources
from pathlib import Path

from krx_ai_trader.shadow.service import doctor, read_status, run_service
from krx_ai_trader.shadow.web import serve_dashboard


@contextmanager
def _resolve_config(
    explicit: str | None,
    local_path: str,
    packaged_name: str,
) -> Iterator[Path]:
    if explicit is not None:
        yield Path(explicit)
        return
    local = Path(local_path)
    if local.exists():
        yield local
        return
    packaged = resources.files("krx_ai_trader").joinpath(
        "default_configs",
        packaged_name,
    )
    if not packaged.is_file():
        raise FileNotFoundError(
            f"No local or packaged default config is available for {packaged_name}"
        )
    with resources.as_file(packaged) as resolved:
        yield resolved


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="krx-ai-trader",
        description="Leakage-aware Korean equity research and paper-trading tools",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    research = subparsers.add_parser(
        "research",
        help="Fetch five years, run 10 strategies, walk-forward ML, and write artifacts",
    )
    research.add_argument(
        "--config",
        default=None,
        help="Research YAML (default: ./configs, then packaged default)",
    )
    research.add_argument(
        "--universe",
        default=None,
        help="Universe YAML (default: ./configs, then packaged default)",
    )
    research.add_argument("--refresh-data", action="store_true")

    shadow = subparsers.add_parser(
        "shadow",
        help="Operate the bootstrap-only Mac Studio shadow supervisor",
    )
    shadow_commands = shadow.add_subparsers(dest="shadow_command", required=True)

    def add_shadow_paths(command: argparse.ArgumentParser) -> None:
        command.add_argument(
            "--config",
            default=None,
            help="Shadow YAML (default: ./configs, then packaged default)",
        )
        command.add_argument(
            "--env-file",
            default=None,
            help="Optional chmod-600 KEY=VALUE file for integrations",
        )
        command.add_argument(
            "--state-dir",
            required=True,
            help="Directory for heartbeat status and SQLite state",
        )

    shadow_run = shadow_commands.add_parser(
        "run",
        help="Run the no-order heartbeat and Slack-outbox supervisor",
    )
    add_shadow_paths(shadow_run)
    shadow_run.add_argument(
        "--once",
        action="store_true",
        help="Write one heartbeat and exit (for installation verification)",
    )

    shadow_doctor = shadow_commands.add_parser(
        "doctor",
        help="Validate config, permissions, state storage, and safety boundary",
    )
    add_shadow_paths(shadow_doctor)

    shadow_status = shadow_commands.add_parser(
        "status",
        help="Print the latest supervisor status as JSON",
    )
    shadow_status.add_argument("--state-dir", required=True)

    shadow_dashboard = shadow_commands.add_parser(
        "dashboard",
        help="Serve a read-only loopback dashboard",
    )
    shadow_dashboard.add_argument("--state-dir", required=True)
    shadow_dashboard.add_argument("--host", default="127.0.0.1")
    shadow_dashboard.add_argument("--port", type=int, default=8765)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "research":
        # Keep the always-on shadow process free of research, strategy, ML, and
        # broker imports. They are intentionally loaded only for this batch command.
        from krx_ai_trader.research import run_research

        with ExitStack() as stack:
            config_path = stack.enter_context(
                _resolve_config(
                    args.config,
                    "configs/research.yaml",
                    "research.yaml",
                )
            )
            universe_path = stack.enter_context(
                _resolve_config(
                    args.universe,
                    "configs/universe_kr_largecap.yaml",
                    "universe_kr_largecap.yaml",
                )
            )
            summary = run_research(
                config_path=config_path,
                universe_path=universe_path,
                refresh_data=args.refresh_data,
            )
        print(json.dumps(summary["artifacts"], ensure_ascii=False, indent=2))
        return

    if args.command != "shadow":
        raise RuntimeError(f"Unsupported command: {args.command}")
    if args.shadow_command == "status":
        print(json.dumps(read_status(args.state_dir), ensure_ascii=False, indent=2))
        return
    if args.shadow_command == "dashboard":
        serve_dashboard(
            state_dir=args.state_dir,
            host=args.host,
            port=args.port,
        )
        return

    with _resolve_config(
        args.config,
        "configs/shadow.yaml",
        "shadow.yaml",
    ) as config_path:
        if args.shadow_command == "doctor":
            result = doctor(
                config_path=config_path,
                env_file=args.env_file,
                state_dir=args.state_dir,
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            if not result["ok"]:
                raise SystemExit(1)
            return
        if args.shadow_command == "run":
            run_service(
                config_path=config_path,
                env_file=args.env_file,
                state_dir=args.state_dir,
                once=args.once,
            )
            return
    raise RuntimeError(f"Unsupported shadow command: {args.shadow_command}")


if __name__ == "__main__":
    main()
