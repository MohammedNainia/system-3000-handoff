from __future__ import annotations

import csv
from pathlib import Path
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import build_69etf_min30_cagr_projection_yearly_cagr_selection as cagrmod
import build_69etf_min60_cagr_projection_trade_log_exact_columns as etf60
import build_combined_etf_plus_stock186_min100_cagr_yearly as min100
import build_combined_etf_plus_stock186_min100_cagr_yearly_2x_all_stocks as min100_2x_all
import build_combined_etf_plus_stock186_min100_cagr_yearly_2x_lowdd_stocks as min100_2x_lowdd
import build_combined_etf_plus_stock186_min120_cagr_yearly_2x_lowdd_stocks as min120_2x_lowdd
import build_leverage_etfs_combos_same_layout_new_branches as engine


SOURCE = ROOT / "New Smaller Systems - 7_10 ETFs+Stocks 100+ CAGR pro% Log.csv"
OUTPUT = ROOT / "New Smaller Systems - 7_10 ETFs+Stocks 100+ CAGR pro% Log - Added Metrics.csv"
START = pd.Timestamp("2020-01-01")
END = pd.Timestamp("2026-12-31")
NEW_COLUMNS = [
    "Winning Trades %",
    "Winning Months %",
    "Winning Trades In A Row",
    "Losing Trades In A Row",
    "Avg Trades Per Month",
]


def fmt_pct(value: float) -> str:
    return f"{value:.1f}%"


def fmt_num(value: float) -> str:
    return f"{value:.1f}"


def month_periods(start: pd.Timestamp, end: pd.Timestamp) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    periods = []
    cursor = pd.Timestamp(start.year, start.month, 1)
    final = pd.Timestamp(end.year, end.month, 1)
    while cursor <= final:
        month_start = max(cursor, start)
        month_end = min(cursor + pd.offsets.MonthEnd(0), end)
        periods.append((month_start, month_end))
        cursor = cursor + pd.DateOffset(months=1)
    return periods


def max_streak(values: list[bool], target: bool) -> int:
    best = current = 0
    for value in values:
        if value == target:
            current += 1
            best = max(best, current)
        else:
            current = 0
    return best


def period_stats(selected: pd.DataFrame, equity: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> list[str]:
    dates = pd.to_datetime(selected["entry_date"]).dt.normalize()
    frame = selected.loc[dates.between(start, end)].copy()
    frame = frame.sort_values(["entry_date", "condition"]).reset_index(drop=True)
    total = len(frame)
    if total:
        wins = pd.to_numeric(frame["pnl_pct"], errors="coerce").fillna(0.0) > 0.0
        winning_trades = float(wins.mean() * 100.0)
        win_streak = max_streak(wins.tolist(), True)
        loss_streak = max_streak(wins.tolist(), False)
    else:
        winning_trades = 0.0
        win_streak = 0
        loss_streak = 0

    months = month_periods(start, end)
    winning_months = 0
    for month_start, month_end in months:
        part = equity[(equity.index >= month_start) & (equity.index <= month_end)]
        if part.empty:
            continue
        earlier = equity[equity.index < month_start]
        baseline = float(earlier.iloc[-1]) if not earlier.empty else float(part.iloc[0])
        profit = float(part.iloc[-1]) - baseline
        if profit > 0:
            winning_months += 1
    month_count = len(months)
    winning_month_pct = (winning_months / month_count * 100.0) if month_count else 0.0
    avg_trades_month = total / month_count if month_count else 0.0

    return [
        fmt_pct(winning_trades),
        fmt_pct(winning_month_pct),
        str(win_streak),
        str(loss_streak),
        fmt_num(avg_trades_month),
    ]


def choose_and_portfolio(branch_frame: pd.DataFrame, leverage_map: dict[str, float] | None = None):
    branches = min100.parse_branches(branch_frame)
    scores = dict(zip(branch_frame["Condition"], branch_frame["IS CAGR Projection"].map(min100.number)))
    raw, curves, trades = cagrmod.load_with_progress_parallel(branches)
    raw["entry_date"] = pd.to_datetime(raw["entry_date"]).dt.normalize()
    raw["exit_date"] = pd.to_datetime(raw["exit_date"]).dt.normalize()
    raw = raw[raw["entry_date"].between(START, END)].copy()
    if leverage_map:
        curves, trades, raw = min100_2x_lowdd.leverage_components(curves, trades, raw, leverage_map)
    selected = cagrmod.choose_by_cagr_projection(raw, scores)
    overlap = raw.groupby("entry_date").size().sub(1)
    selected["overlap_count"] = selected["entry_date"].map(overlap).fillna(0).astype(int)
    used = set(selected["condition"])
    curves = {key: value for key, value in curves.items() if key in used}
    trades = {key: value for key, value in trades.items() if key in used}
    equity, portfolio_trades, invested = engine.build_portfolio("extra metrics", selected, curves, trades)
    return selected, equity


def system_base_min100():
    stocks = min100.stock_186_min100_frame()
    etfs = min100.etf_min60_frame()
    union = (
        pd.concat([stocks, etfs], ignore_index=True)
        .drop_duplicates("Condition", keep="first")
        .sort_values(["_cagr_projection", "_timar1", "Condition"], ascending=[False, False, True])
        .reset_index(drop=True)
    )
    return choose_and_portfolio(union)


def system_min100_lowdd_2x():
    stocks = min100_2x_lowdd.leveraged_stock_frame()
    etfs = min100.etf_min60_frame()
    union = (
        pd.concat([stocks, etfs], ignore_index=True)
        .drop_duplicates("Condition", keep="first")
        .sort_values(["_cagr_projection", "_timar1", "Condition"], ascending=[False, False, True])
        .reset_index(drop=True)
    )
    leverage_map = {str(row["Condition"]): float(row.get("Leverage Multiplier", 1.0)) for _, row in stocks.iterrows()}
    return choose_and_portfolio(union, leverage_map)


def system_min120_lowdd_2x():
    stocks = min120_2x_lowdd.stock_186_min120_frame()
    etfs = min100.etf_min60_frame()
    union = (
        pd.concat([stocks, etfs], ignore_index=True)
        .drop_duplicates("Condition", keep="first")
        .sort_values(["_cagr_projection", "_timar1", "Condition"], ascending=[False, False, True])
        .reset_index(drop=True)
    )
    leverage_map = {str(row["Condition"]): float(row.get("Leverage Multiplier", 1.0)) for _, row in stocks.iterrows()}
    return choose_and_portfolio(union, leverage_map)


def system_min100_all_2x():
    stocks = min100_2x_all.leveraged_stock_frame()
    etfs = min100.etf_min60_frame()
    union = (
        pd.concat([stocks, etfs], ignore_index=True)
        .drop_duplicates("Condition", keep="first")
        .sort_values(["_cagr_projection", "_timar1", "Condition"], ascending=[False, False, True])
        .reset_index(drop=True)
    )
    leverage_map = {str(row["Condition"]): 2.0 for _, row in stocks.iterrows()}
    return choose_and_portfolio(union, leverage_map)


def system_etf_only():
    frame = etf60.load_branch_source().copy()
    frame["_cagr_projection"] = frame["IS CAGR Projection"].map(etf60.number)
    frame["_timar1"] = frame["IS TIMAR1"].map(etf60.number)
    return choose_and_portfolio(frame)


def stats_by_label(selected: pd.DataFrame, equity: pd.Series) -> dict[str, list[str]]:
    last_date = min(pd.Timestamp(equity.index[-1]), END)
    output = {"2020-2026": period_stats(selected, equity, START, last_date)}
    for year in range(last_date.year, START.year - 1, -1):
        year_start = pd.Timestamp(year, 1, 1)
        year_end = min(pd.Timestamp(year, 12, 31), last_date)
        output[str(year)] = period_stats(selected, equity, year_start, year_end)
    return output


def build_all_stats() -> list[dict[str, list[str]]]:
    builders = [
        ("base 100", system_base_min100),
        ("100 lowdd 2x", system_min100_lowdd_2x),
        ("120 lowdd 2x", system_min120_lowdd_2x),
        ("100 all 2x", system_min100_all_2x),
        ("etf only", system_etf_only),
    ]
    result = []
    for name, builder in builders:
        print(f"[{name}] rebuilding selected trades for added metrics", flush=True)
        selected, equity = builder()
        result.append(stats_by_label(selected, equity))
        print(f"[{name}] selected trades={len(selected)}", flush=True)
    return result


def main() -> int:
    with SOURCE.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    if len(rows) < 3:
        raise RuntimeError("Source CSV is too short.")
    width = max(len(row) for row in rows)
    for row in rows:
        row.extend([""] * (width - len(row)))

    all_stats = build_all_stats()
    header_row_index = 2
    rows[header_row_index].extend(NEW_COLUMNS)
    block_index = -1
    for idx, row in enumerate(rows):
        text = "\n".join(cell for cell in row if cell.strip())
        if idx not in (0, header_row_index) and "CAGR" in text and not row[0].strip() and "Buys" not in text:
            block_index += 1
        label = row[0].strip()
        if 0 <= block_index < len(all_stats) and label in all_stats[block_index]:
            row.extend(all_stats[block_index][label])
        elif idx != header_row_index:
            row.extend([""] * len(NEW_COLUMNS))

    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle).writerows(rows)
    print(f"Wrote {OUTPUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
