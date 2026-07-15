from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import corrected_backtester as cb


def main() -> int:
    parser = argparse.ArgumentParser(description="Build corrected portfolio from a corrected branch pool.")
    parser.add_argument("--config", default="config/system_config.json")
    parser.add_argument("--branch-pool", default="outputs/01_branch_pool_corrected.csv")
    parser.add_argument("--prefix", default="system_corrected")
    args = parser.parse_args()

    config = cb.load_config(Path(args.config))
    repo = Path(config["_repo_root"])
    output_dir = Path(config["_output_dir"])
    branch_pool = pd.read_csv(repo / args.branch_pool, dtype=str, keep_default_na=False)
    filtered, leverage_map = cb.apply_system_filters(config, branch_pool)
    filtered.to_csv(output_dir / f"{args.prefix}_filtered_branch_pool.csv", index=False, encoding="utf-8-sig")

    raw, curves, _ = cb.replay_branch_pool(config, filtered)
    if raw.empty:
        raise RuntimeError("No OOS signals generated.")
    selected = cb.select_one_per_day(raw)
    equity, invested, trades, open_counts = cb.build_portfolio(config, selected, curves, leverage_map)
    report_rows = cb.portfolio_report_rows(config, equity, invested, trades)

    selected.to_csv(output_dir / f"{args.prefix}_selected_signals.csv", index=False, encoding="utf-8-sig")
    trades.to_csv(output_dir / f"{args.prefix}_selected_trades.csv", index=False, encoding="utf-8-sig")
    cb.write_csv(output_dir / f"{args.prefix}_yearly.csv", report_rows)
    pd.DataFrame({"Date": equity.index, "Equity": equity.values, "InvestedPct": invested.values, "OpenTrades": open_counts.values}).to_csv(
        output_dir / f"{args.prefix}_equity_curve.csv", index=False, encoding="utf-8-sig"
    )

    print(f"Filtered branches: {len(filtered)}")
    print(f"Selected OOS trades: {len(selected)}")
    print(f"Actually traded branches: {selected['condition'].nunique()}")
    print(f"Overlapping duplicate signals: {int(selected['overlap_count'].sum())}")
    print(f"Max open trades observed: {int(open_counts.max()) if len(open_counts) else 0}")
    print(f"Wrote {output_dir / f'{args.prefix}_yearly.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
