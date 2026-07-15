from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import corrected_backtester as cb


def branch_metrics(config: dict, condition: str) -> list[dict[str, object]]:
    match = cb.CONDITION_RE.fullmatch(condition)
    if not match:
        raise ValueError(f"Bad condition: {condition}")
    period, ticker, threshold = match.groups()
    branch = cb.Branch(ticker=ticker, period=int(period), threshold=int(threshold))
    price = cb.load_price(config, ticker)
    curve, trades = cb.replay_branch(config, branch, price)
    if curve.empty:
        return []
    equity = 100_000.0 + curve
    invested = pd.Series(0.0, index=equity.index)
    for _, trade in trades.iterrows():
        mask = (invested.index > trade["entry_date"]) & (invested.index <= trade["exit_date"])
        invested.loc[mask] = 100.0
    spy = cb.load_price(config, "SPY").set_index("Date")["Adj_Close"].astype(float).sort_index()
    is_end = pd.Timestamp(config["is_end"])
    oos_start = pd.Timestamp(config["oos_start"])
    rows = []
    for sample, start, end in [
        ("IS", equity.index[0], min(is_end, equity.index[-1])),
        ("OOS", max(oos_start, equity.index[0]), equity.index[-1]),
    ]:
        row = cb.summarize_equity(sample, equity, invested, trades, spy, start, end, float(config["capital"]))
        row = {
            "Condition": condition,
            "Ticker": ticker,
            "Group": cb.ticker_group(config, ticker),
            "Sample": sample,
            "Period Start": cb.fmt_date(pd.Timestamp(start)),
            "Period End": cb.fmt_date(pd.Timestamp(end)),
            **row,
        }
        rows.append(row)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Export IS/OOS metrics for branches that actually traded.")
    parser.add_argument("--config", default="config/system_config.json")
    parser.add_argument("--selected", default="outputs/system_corrected_selected_signals.csv")
    parser.add_argument("--output", default="outputs/03_traded_branch_metrics.csv")
    args = parser.parse_args()

    config = cb.load_config(Path(args.config))
    repo = Path(config["_repo_root"])
    selected = pd.read_csv(repo / args.selected, dtype=str, keep_default_na=False)
    conditions = sorted(selected["condition"].drop_duplicates())
    rows: list[dict[str, object]] = []
    for i, condition in enumerate(conditions, start=1):
        rows.extend(branch_metrics(config, condition))
        if i % 25 == 0 or i == len(conditions):
            print(f"[METRICS {i}/{len(conditions)}] {condition}", flush=True)
    out = repo / args.output
    cb.write_csv(out, rows)
    print(f"Traded branches: {len(conditions)}")
    print(f"Rows: {len(rows)}")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
