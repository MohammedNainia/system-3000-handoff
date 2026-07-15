from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import corrected_backtester as cb


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate corrected output consistency.")
    parser.add_argument("--config", default="config/system_config.json")
    parser.add_argument("--trades", default="outputs/system_corrected_selected_trades.csv")
    parser.add_argument("--selected", default="outputs/system_corrected_selected_signals.csv")
    args = parser.parse_args()

    config = cb.load_config(Path(args.config))
    repo = Path(config["_repo_root"])
    capital = float(config["capital"])
    trades = pd.read_csv(repo / args.trades, dtype=str, keep_default_na=False)
    selected = pd.read_csv(repo / args.selected, dtype=str, keep_default_na=False)

    issues: list[str] = []
    if not trades.empty:
        profit_pct = pd.to_numeric(trades["pnl_pct"], errors="coerce")
        profit_dollar = pd.to_numeric(trades["pnl_dollar"], errors="coerce")
        expected = (profit_dollar / capital * 100.0).round(4)
        bad = (profit_pct.round(4) - expected).abs() > 0.0001
        if bool(bad.any()):
            issues.append(f"Profit % mismatch rows: {int(bad.sum())}")

        entries = pd.to_datetime(trades["entry_date"], errors="coerce")
        exits = pd.to_datetime(trades["exit_date"], errors="coerce")
        if bool((exits < entries).any()):
            issues.append("Some trades exit before entry.")

    duplicate_selected_days = int(pd.to_datetime(selected["entry_date"], errors="coerce").duplicated().sum()) if not selected.empty else 0
    if duplicate_selected_days:
        issues.append(f"More than one selected trade on same entry date: {duplicate_selected_days}")

    print(f"Selected trades: {len(selected)}")
    print(f"Selected unique entry dates: {pd.to_datetime(selected['entry_date']).nunique() if not selected.empty else 0}")
    print(f"Traded branch count: {selected['condition'].nunique() if not selected.empty else 0}")
    print(f"Trade rows: {len(trades)}")
    if issues:
        print("VALIDATION FAILED")
        for issue in issues:
            print(f"- {issue}")
        return 1
    print("VALIDATION PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
