from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import corrected_backtester as cb


def main() -> int:
    parser = argparse.ArgumentParser(description="Build corrected IS branch pool.")
    parser.add_argument("--config", default="config/system_config.json")
    parser.add_argument("--groups", nargs="+", default=["leveraged", "nonlev_old", "nonlev_new"])
    parser.add_argument("--output", default="outputs/01_branch_pool_corrected.csv")
    args = parser.parse_args()

    config = cb.load_config(Path(args.config))
    passing_tickers, screening = cb.screen_tickers(config, args.groups)
    output = Path(config["_repo_root"]) / args.output
    screening_output = output.with_name(output.stem + "_ticker_screening.csv")
    screening.to_csv(screening_output, index=False, encoding="utf-8-sig")

    frame = cb.build_branch_pool(config, args.groups, passing_tickers)
    frame.to_csv(output, index=False, encoding="utf-8-sig")
    print(f"Groups: {', '.join(args.groups)}")
    print(f"Ticker screen pass: {len(passing_tickers)} / {len(screening)}")
    print(f"Wrote {screening_output}")
    print(f"Passing branches: {len(frame)}")
    print(f"Tickers with passing branches: {frame['Ticker'].nunique() if not frame.empty else 0}")
    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
