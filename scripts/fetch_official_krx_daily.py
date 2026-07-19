from __future__ import annotations

import argparse
import json
from datetime import date

from krx_ai_trader.config import load_universe
from krx_ai_trader.data.krx_openapi import KrxOpenApiDailyProvider


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch immutable official KRX daily market snapshots",
    )
    parser.add_argument("--start", required=True, type=date.fromisoformat)
    parser.add_argument(
        "--end",
        type=date.fromisoformat,
        default=date.today(),
    )
    parser.add_argument(
        "--universe",
        default="configs/universe_legacy_turtle.yaml",
    )
    parser.add_argument(
        "--cache-dir",
        default="data/krx_openapi",
    )
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    provider = KrxOpenApiDailyProvider(cache_dir=args.cache_dir)
    result = provider.fetch(
        load_universe(args.universe),
        args.start,
        args.end,
        refresh=args.refresh,
    )
    print(
        json.dumps(
            {
                "rows": len(result.bars),
                "manifest": result.manifest_path.as_posix(),
                "raw_cache": result.raw_cache_dir.as_posix(),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
