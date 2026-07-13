from __future__ import annotations

import csv
from pathlib import Path
import re
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import build_leverage_etfs_combos_same_layout_new_branches as lev
import build_long_tickers_summary_with_noncorrelated as original


MAX_DD_RESULTS = ROOT / "best3_branches_by_is_max_dd_long_leverage_etfs.csv"
OUTPUT = ROOT / "New Smaller Systems - Long Plus Max DD Branches Trade Log.csv"
START = pd.Timestamp("2020-01-01")
END = pd.Timestamp("2026-12-31")
CONDITION_RE = re.compile(r"^(\d+)d RSI ([A-Z]+) LT(\d+)$")
WIDTH = 33

HEADERS = [
    "", "Date", "Condition", "IS AVG 20D Vol", "OOS AVG 20D Vol",
    "Daily \nNon-Overlapping\nTrades", "Selection", "Dup Trades", "Buy Date", "Sell Date",
    "Profit %", "Profit $", "TIMAR1", "Max DD %", "SPY Max DD", "Time In Market %",
    "Time In Cash%", "Total Trades", "AVG Holding Period", "Max Holding Period", "CAGR %",
    "CAGR % Projection", "Return $", "SPY Profit %", "Trade EFF x CAGR 100%",
    "W% x PL%\n(Trade Eff)", "Win %", "AVG P&L %", "Return / Drawdown (CALMAR)",
    "Reward to Risk Ratio", "Average Profit Per Trade %", "Avg Winning Trade %", "Profit %",
]


def load_union_branches() -> tuple[list[tuple[str, int, int]], int, int]:
    old = [branch for _name, branches in original.SYSTEMS for branch in branches]
    results = pd.read_csv(MAX_DD_RESULTS, dtype=str, keep_default_na=False)
    new = []
    for condition in results.loc[results["Condition"] != "", "Condition"].drop_duplicates():
        match = CONDITION_RE.fullmatch(condition.strip())
        if not match:
            raise ValueError(f"Invalid branch condition: {condition}")
        period, ticker, threshold = match.groups()
        new.append((ticker, int(period), int(threshold)))
    union = list(dict.fromkeys(old + new))
    return union, len(old), len(new)


def clean(value: object) -> object:
    text = str(value).strip().lower()
    return "" if text in {"inf", "-inf", "infinity", "-infinity", "nan"} else value


def metric_values(metrics: dict[str, object], trade_count: int) -> list[object]:
    values = [
        metrics["TIMAR1"], metrics["Max DD %"], metrics["SPY Max DD"],
        metrics["Time In Market %"], metrics["Time In Cash%"], trade_count,
        metrics["AVG Holding Period"], metrics["Max Holding Period"], metrics["CAGR %"],
        metrics["CAGR % Projection"], metrics["Return $"], metrics["SPY Profit %"],
        metrics["Trade EFF x CAGR 100%"], metrics["W% x PL%\n(Trade Eff)"],
        metrics["Win %"], metrics["AVG P&L %"], metrics["Return / Drawdown (CALMAR)"],
        metrics["Reward to Risk Ratio"], metrics["Average Profit Per Trade %"],
        metrics["Avg Winning Trade %"], metrics["Profit %"],
    ]
    return [clean(value) for value in values]


def summary_row(label, selected, portfolio, spy, start, end):
    equity, trades, invested = portfolio
    dates = pd.to_datetime(selected["entry_date"])
    count = int(((dates >= start) & (dates <= end)).sum())
    metrics = lev.summarize_system_slice_full(label, equity, invested, trades, spy, start, end)
    row = [""] * WIDTH
    row[1] = label
    row[5] = f"{count} Buys"
    row[6] = "R/S"
    if metrics is not None:
        row[12:33] = metric_values(metrics, count)
    return row


def trade_rows(raw: pd.DataFrame, selected: pd.DataFrame, dt: pd.Timestamp) -> list[list[object]]:
    group = raw[raw["entry_date"] == dt].copy()
    selected_row = selected[selected["entry_date"] == dt].iloc[0]
    group["selected"] = group["trade_id"] == selected_row["trade_id"]
    group = group.sort_values(["selected", "branch_rank"], ascending=[False, True])
    rows = []
    duplicate_count = len(group) - 1
    for index, (_, trade) in enumerate(group.iterrows()):
        row = [""] * WIDTH
        row[1] = lev.fmt_trade_date(dt)
        row[2] = trade["condition"]
        if index == 0:
            row[6] = "R/S"
            row[7] = duplicate_count
        row[8] = lev.fmt_trade_date(dt)
        row[9] = lev.fmt_trade_date(pd.Timestamp(trade["exit_date"]))
        row[10] = f"{float(trade['pnl_pct']):.2f}%"
        row[11] = lev.fmt_money(float(trade["pnl_dollar"]))
        rows.append(row)
    return rows


def main() -> int:
    branches, old_count, maxdd_count = load_union_branches()
    raw, selected, curves, trades_by_component = lev.load_selected_branch_level(branches)
    raw["entry_date"] = pd.to_datetime(raw["entry_date"]).dt.normalize()
    selected["entry_date"] = pd.to_datetime(selected["entry_date"]).dt.normalize()
    raw_oos = raw[(raw["entry_date"] >= START) & (raw["entry_date"] <= END)].copy()
    selected_oos = selected[(selected["entry_date"] >= START) & (selected["entry_date"] <= END)].copy()
    portfolio = lev.build_portfolio("Long Plus Max DD Branches", selected, curves, trades_by_component)
    spy = lev.opt.load_spy_benchmark()
    last_date = pd.Timestamp(portfolio[0].index[-1])

    rows = [[""] * WIDTH for _ in range(3)]
    rows[0][1] = (
        "Long Leverage Trade Log - Previous Branches + Max DD Branches\n"
        f"1 Trade Per Day | {len(selected_oos)} Unique Trades | {len(branches)} Unique Branches"
    )
    rows[2] = HEADERS

    for year in range(min(END.year, last_date.year), START.year - 1, -1):
        year_start = pd.Timestamp(year, 1, 1)
        year_end = min(pd.Timestamp(year, 12, 31), last_date)
        rows.append(summary_row(str(year), selected_oos, portfolio, spy, year_start, year_end))
        max_month = year_end.month if year == year_end.year else 12
        for month in range(max_month, 0, -1):
            month_start = pd.Timestamp(year, month, 1)
            month_end = min(month_start + pd.offsets.MonthEnd(0), last_date)
            rows.append(
                summary_row(month_start.strftime("%B").upper(), selected_oos, portfolio, spy, month_start, month_end)
            )
            dates = selected_oos.loc[
                (selected_oos["entry_date"].dt.year == year)
                & (selected_oos["entry_date"].dt.month == month),
                "entry_date",
            ].sort_values(ascending=False)
            for dt in dates:
                rows.extend(trade_rows(raw_oos, selected_oos, pd.Timestamp(dt)))

    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle).writerows(rows)

    print(f"Previous branches: {old_count}")
    print(f"Max DD selections: {maxdd_count}")
    print(f"Unique union branches: {len(branches)}")
    print(f"Unique first-trigger trades: {len(selected_oos)}")
    print(f"Duplicate trigger rows: {len(raw_oos) - len(selected_oos)}")
    print(f"Wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
