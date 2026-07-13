from __future__ import annotations

import csv
from pathlib import Path
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import build_78branch_all_selections_yearly_only as helper
import build_expanded_core_metrics_trade_log as expanded
import build_leverage_etfs_combos_same_layout_new_branches as lev
import build_long_plus_maxdd_branches_trade_log as unionmod
import build_rs_mbs_mbs_v2_trade_log as selectors


LAYOUT_SOURCE = ROOT / "New Smaller Systems - Core Metrics Sheet (1).csv"
OUTPUT = ROOT / "New Smaller Systems - Core Metrics Sheet - P_S.csv"
START = pd.Timestamp("2020-01-01")
END = pd.Timestamp("2026-12-31")
WIDTH = 29


def clean(value: object) -> object:
    return "" if str(value).strip().lower() in {"inf", "-inf", "infinity", "-infinity", "nan"} else value


def summary_row(label, selected, portfolio, spy, start, end):
    equity, trades, invested = portfolio
    dates = pd.to_datetime(selected["entry_date"])
    count = int(((dates >= start) & (dates <= end)).sum())
    metrics = lev.summarize_system_slice_full(label, equity, invested, trades, spy, start, end)
    row = [""] * WIDTH
    row[0] = label
    row[2] = f"{count} Buys"
    row[3] = "P/S"
    if metrics is None:
        trading_days = int(((spy.index >= start) & (spy.index <= end)).sum())
        row[15] = f"{(count / trading_days * 100.0):.2f}%" if trading_days else ""
        row[17] = count
        return row
    row[7] = metrics["Profit %"]
    row[8] = metrics["SPY Profit %"]
    row[9] = metrics["Return $"]
    row[10] = metrics["TIMAR1"]
    row[11] = metrics["Max DD %"]
    row[12] = metrics["SPY Max DD"]
    row[13] = metrics["Win %"]
    row[14] = metrics["Time In Market %"]
    trading_days = int(((spy.index >= start) & (spy.index <= end)).sum())
    row[15] = f"{(count / trading_days * 100.0):.2f}%" if trading_days else ""
    row[16] = metrics["Time In Cash%"]
    row[17] = count
    row[18] = metrics["AVG Holding Period"]
    row[19] = metrics["Max Holding Period"]
    row[20] = metrics["CAGR %"]
    row[21] = metrics["CAGR % Projection"]
    row[22] = metrics["Trade EFF x CAGR 100%"]
    row[23] = metrics["W% x PL%\n(Trade Eff)"]
    row[24] = metrics["AVG P&L %"]
    row[25] = metrics["Return / Drawdown (CALMAR)"]
    row[26] = metrics["Reward to Risk Ratio"]
    row[27] = metrics["Average Profit Per Trade %"]
    row[28] = metrics["Avg Winning Trade %"]
    return [clean(value) for value in row]


def detail_rows(raw, selected, dt):
    group = raw[raw["entry_date"] == dt].copy()
    selected_id = selected.loc[selected["entry_date"] == dt, "trade_id"].iloc[0]
    group["kept"] = group["trade_id"] == selected_id
    group = group.sort_values(["kept", "branch_rank"], ascending=[False, True])
    rows = []
    for index, (_, trade) in enumerate(group.iterrows()):
        row = [""] * WIDTH
        row[0] = lev.fmt_trade_date(dt)
        row[1] = trade["condition"]
        if index == 0:
            row[3] = "P/S"
            row[4] = len(group) - 1
        row[5] = lev.fmt_trade_date(dt)
        row[6] = lev.fmt_trade_date(pd.Timestamp(trade["exit_date"]))
        row[7] = f"{float(trade['pnl_pct']):.2f}%"
        row[9] = lev.fmt_money(float(trade["pnl_dollar"]))
        rows.append(row)
    return rows


def main() -> int:
    original, _, _ = unionmod.load_union_branches()
    branches = list(dict.fromkeys(original + expanded.EXTRA_BRANCHES))
    raw, _random, curves, trades_by_component = lev.load_selected_branch_level(branches)
    for frame in (raw,):
        frame["entry_date"] = pd.to_datetime(frame["entry_date"]).dt.normalize()
    raw = raw[(raw["entry_date"] >= START) & (raw["entry_date"] <= END)].copy()
    groups = helper.build_groups(raw)
    contexts = helper.build_contexts(curves, trades_by_component)
    all_selections, _daily = selectors.choose_rows(groups, contexts)
    selected = all_selections["P/S"].copy()
    selected["entry_date"] = pd.to_datetime(selected["entry_date"]).dt.normalize()
    portfolio = lev.build_portfolio("P/S", selected, curves, trades_by_component)
    spy = lev.opt.load_spy_benchmark()
    last_date = min(pd.Timestamp(portfolio[0].index[-1]), END)

    layout = pd.read_csv(LAYOUT_SOURCE, header=None, dtype=str, keep_default_na=False)
    rows = [[""] * WIDTH for _ in range(2)]
    rows[0][0] = (
        "Long Leverage Trade Log - All Selectors Including Max DD\n\n"
        f"1 Trade Per Day | {len(selected)} Unique Trades | {len(branches)} Unique Branches\n\n"
        "$100k Fixed Total Capital\nProfit % As Branch Selection"
    )
    rows[1] = layout.iloc[1].tolist()
    rows[1].insert(15, "MB TIME INMARKET %")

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
        if year != START.year:
            rows.append([""] * WIDTH)

    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle).writerows(rows)
    print(f"Branches: {len(branches)}")
    print(f"P/S trades: {len(selected)}")
    print(f"Rows: {len(rows)}")
    print(f"Wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
