from __future__ import annotations

import argparse
import json

from krx_ai_trader.legacy_research import run_legacy_turtle_research


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Backtest the checked-in legacy TurtleTrader over 5Y and 1Y",
    )
    parser.add_argument("--refresh-data", action="store_true")
    parser.add_argument(
        "--output-dir",
        default="artifacts/legacy_turtle",
    )
    args = parser.parse_args()
    summary = run_legacy_turtle_research(
        refresh_data=args.refresh_data,
        output_dir=args.output_dir,
    )
    print(json.dumps(summary["artifacts"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
