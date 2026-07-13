from __future__ import annotations

import csv
from pathlib import Path
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import build_leverage_etfs_combos_same_layout_new_branches as lev
import build_long_plus_maxdd_branches_trade_log as unionmod


LAYOUT_SOURCE = ROOT / "New Smaller Systems - Core Metrics Sheet.csv"
OUTPUT = ROOT / "New Smaller Systems - Core Metrics Sheet - Expanded Branches.csv"
START = pd.Timestamp("2020-01-01")
END = pd.Timestamp("2026-12-31")
WIDTH = 30

EXTRA_BRANCHES = [
    ("TQQQ", 8, 28), ("TQQQ", 8, 29), ("TQQQ", 9, 29), ("TQQQ", 9, 30),
    ("TQQQ", 10, 30), ("TQQQ", 10, 31), ("TQQQ", 11, 31), ("TQQQ", 11, 32),
    ("TQQQ", 12, 33), ("TQQQ", 13, 34),
    ("UPRO", 13, 36), ("UPRO", 14, 36), ("UPRO", 14, 37),
    ("UPRO", 15, 37), ("UPRO", 16, 37), ("UPRO", 17, 37),
    ("UPRO", 18, 38), ("UPRO", 20, 39), ("UPRO", 21, 39),
    ("SSO", 7, 25), ("SSO", 10, 28), ("SSO", 10, 29),
    ("QLD", 5, 20), ("QLD", 6, 22), ("QLD", 6, 23), ("QLD", 7, 25),
    ("QLD", 7, 26), ("QLD", 8, 28), ("QLD", 9, 29), ("QLD", 10, 29),
    ("QLD", 11, 29), ("QLD", 11, 30), ("QLD", 13, 30),
    ("TECL", 11, 30),
]


def clean(value: object) -> object:
    return "" if str(value).strip().lower() in {"inf", "-inf", "infinity", "-infinity", "nan"} else value


def summary_row(label, selected, portfolio, spy, start, end):
    equity, trades, invested = portfolio
    dates = pd.to_datetime(selected["entry_date"])
    count = int(((dates >= start) & (dates <= end)).sum())
    metrics = lev.summarize_system_slice_full(label, equity, invested, trades, spy, start, end)
    row = [""] * WIDTH
    row[1] = label
    row[3] = f"{count} Buys"
    row[4] = "R/S"
    if metrics is None:
        row[17] = count
        return row
    row[8] = metrics["Profit %"]
    row[9] = metrics["SPY Profit %"]
    row[10] = metrics["Return $"]
    row[11] = metrics["TIMAR1"]
    row[12] = metrics["Max DD %"]
    row[13] = metrics["SPY Max DD"]
    row[14] = metrics["Win %"]
    row[15] = metrics["Time In Market %"]
    row[16] = metrics["Time In Cash%"]
    row[17] = count
    row[18] = metrics["AVG Holding Period"]
    row[19] = metrics["Max Holding Period"]
    row[20] = metrics["CAGR %"]
    row[21] = metrics["CAGR % Projection"]
    row[22] = metrics["Return $"]
    row[23] = metrics["Trade EFF x CAGR 100%"]
    row[24] = metrics["W% x PL%\n(Trade Eff)"]
    row[25] = metrics["AVG P&L %"]
    row[26] = metrics["Return / Drawdown (CALMAR)"]
    row[27] = metrics["Reward to Risk Ratio"]
    row[28] = metrics["Average Profit Per Trade %"]
    row[29] = metrics["Avg Winning Trade %"]
    return [clean(value) for value in row]


def detail_rows(raw, selected, dt):
    group = raw[raw["entry_date"] == dt].copy()
    selected_id = selected.loc[selected["entry_date"] == dt, "trade_id"].iloc[0]
    group["kept"] = group["trade_id"] == selected_id
    group = group.sort_values(["kept", "branch_rank"], ascending=[False, True])
    rows = []
    for index, (_, trade) in enumerate(group.iterrows()):
        row = [""] * WIDTH
        row[1] = lev.fmt_trade_date(dt)
        row[2] = trade["condition"]
        if index == 0:
            row[4] = "R/S"
            row[5] = len(group) - 1
        row[6] = lev.fmt_trade_date(dt)
        row[7] = lev.fmt_trade_date(pd.Timestamp(trade["exit_date"]))
        row[8] = f"{float(trade['pnl_pct']):.2f}%"
        row[10] = lev.fmt_money(float(trade["pnl_dollar"]))
        rows.append(row)
    return rows


def main() -> int:
    original_branches, _, _ = unionmod.load_union_branches()
    branches = list(dict.fromkeys(original_branches + EXTRA_BRANCHES))
    raw, selected, curves, trades_by_component = lev.load_selected_branch_level(branches)
    for frame in (raw, selected):
        frame["entry_date"] = pd.to_datetime(frame["entry_date"]).dt.normalize()
    raw = raw[(raw["entry_date"] >= START) & (raw["entry_date"] <= END)].copy()
    selected = selected[(selected["entry_date"] >= START) & (selected["entry_date"] <= END)].copy()
    portfolio = lev.build_portfolio("Expanded Core Metrics", selected, curves, trades_by_component)
    spy = lev.opt.load_spy_benchmark()
    last_date = min(pd.Timestamp(portfolio[0].index[-1]), END)

    layout = pd.read_csv(LAYOUT_SOURCE, header=None, dtype=str, keep_default_na=False)
    rows = [[""] * WIDTH for _ in range(2)]
    rows[0][1] = (
        "Long Leverage Trade Log - Existing + New Combo Branches\n\n"
        f"1 Trade Per Day | {len(selected)} Unique Trades | {len(branches)} Unique Branches\n\n"
        "$100k Fixed Total Capital"
    )
    rows[1] = layout.iloc[1].tolist()

    for year in range(last_date.year, START.year - 1, -1):
        year_start = pd.Timestamp(year, 1, 1)
        year_end = min(pd.Timestamp(year, 12, 31), last_date)
        rows.append(summary_row(str(year), selected, portfolio, spy, year_start, year_end))
        max_month = year_end.month if year == last_date.year else 12
        for month in range(max_month, 0, -1):
            month_start = pd.Timestamp(year, month, 1)
            month_end = min(month_start + pd.offsets.MonthEnd(0), last_date)
            rows.append(summary_row(month_start.strftime("%B").upper(), selected, portfolio, spy, month_start, month_end))
            dates = selected.loc[
                (selected["entry_date"].dt.year == year)
                & (selected["entry_date"].dt.month == month),
                "entry_date",
            ].sort_values(ascending=False)
            for dt in dates:
                rows.extend(detail_rows(raw, selected, pd.Timestamp(dt)))

    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle).writerows(rows)
    print(f"Original branches: {len(original_branches)}")
    print(f"Added branches: {len(branches) - len(original_branches)}")
    print(f"Total branches: {len(branches)}")
    print(f"Unique first-trigger days: {len(selected)}")
    print(f"Days added vs 625: {len(selected) - 625}")
    print(f"Duplicate rows: {len(raw) - len(selected)}")
    print(f"Wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
