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
import build_leverage_etfs_combos_same_layout_new_branches as engine
import build_selected_stocks_three_cagr_timar_trade_log as stocks3


OUTPUT = ROOT / "New Smaller Systems - Combined Stocks ETF CAGR Projection Trade Log.csv"
START = pd.Timestamp("2020-01-01")
END = pd.Timestamp("2026-12-31")
HEADERS = etf60.HEADERS[:2] + ["Ticker Type"] + etf60.HEADERS[2:]
WIDTH = len(HEADERS)


def stock_combined_frame() -> pd.DataFrame:
    source = stocks3.load_branch_source()
    frames = [
        stocks3.filter_system_branches(source, float(system["min_cagr_projection"]), float(system["min_timar1"]))
        for system in stocks3.SYSTEMS
    ]
    frame = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates("Condition", keep="first")
        .sort_values(["_cagr_projection", "_timar1", "Condition"], ascending=[False, False, True])
        .reset_index(drop=True)
    )
    frame["Universe"] = "Stock"
    return frame


def etf_frame() -> pd.DataFrame:
    frame = etf60.load_branch_source().copy()
    frame["_cagr_projection"] = frame["IS CAGR Projection"].map(etf60.number)
    frame["_timar1"] = frame["IS TIMAR1"].map(etf60.number)
    frame["Universe"] = "ETF"
    return frame


def parse_union_branches(frame: pd.DataFrame) -> list[tuple[str, int, int]]:
    branches = []
    for condition in frame["Condition"]:
        match = etf60.CONDITION_RE.fullmatch(str(condition).strip())
        if not match:
            raise RuntimeError(f"Bad condition format: {condition}")
        period, ticker, threshold = match.groups()
        branches.append((ticker, int(period), int(threshold)))
    return branches


def combined_volume_map() -> dict[str, dict[str, str]]:
    volumes = etf60.load_volume_map()
    volumes.update(stocks3.load_volume_map())
    return volumes


def ticker_type_map(union: pd.DataFrame) -> dict[str, str]:
    output: dict[str, str] = {}
    for _, row in union.iterrows():
        ticker = str(row.get("Ticker", "")).strip().upper()
        universe = str(row.get("Universe", "")).strip()
        if not ticker:
            continue
        if universe == "Stock":
            output[ticker] = "Stock"
        else:
            output.setdefault(ticker, "ETF")

    if etf60.LEV_VOLUME_SOURCE.exists():
        lev = pd.read_csv(etf60.LEV_VOLUME_SOURCE, dtype=str, keep_default_na=False)
        if {"Ticker", "Leverage"} <= set(lev.columns):
            for _, row in lev.iterrows():
                ticker = str(row["Ticker"]).strip().upper()
                leverage = str(row["Leverage"]).strip().lower()
                if ticker not in output:
                    continue
                if leverage.startswith("2"):
                    output[ticker] = "2x Lev"
                elif leverage.startswith("3"):
                    output[ticker] = "3x Lev"
                else:
                    output[ticker] = "ETF"
    return output


def detail_row(
    trade: pd.Series,
    branch_metrics: dict[str, dict[str, object]],
    volume_map: dict[str, dict[str, str]],
    type_map: dict[str, str],
    spy: pd.Series,
) -> list[object]:
    entry = pd.Timestamp(trade["entry_date"]).normalize()
    exit_date = pd.Timestamp(trade["exit_date"]).normalize()
    condition = str(trade["condition"])
    match = etf60.CONDITION_RE.fullmatch(condition)
    ticker = match.group(2) if match else ""
    metrics = branch_metrics.get(condition, {})
    volumes = volume_map.get(ticker, {})
    profit_pct = float(trade["pnl_pct"])
    holding_days = max(1, (exit_date - entry).days)
    exit_reason = str(trade.get("exit_reason", "")).strip().upper()
    exit_used = exit_reason if exit_reason in {"QS", "RSI"} else "Open"

    row = [""] * WIDTH
    row[0] = engine.fmt_trade_date(entry)
    row[1] = condition
    row[2] = type_map.get(ticker, "")
    row[3] = "1 Buy"
    row[4] = "CAGR Pro/S"
    row[5] = int(trade.get("overlap_count", 0))
    row[6] = exit_used
    row[7] = volumes.get("IS Last 20D Avg Volume", "")
    row[8] = volumes.get("OOS Last 20D Avg Volume", "")
    row[9] = engine.fmt_trade_date(entry)
    row[10] = engine.fmt_trade_date(exit_date)
    row[11] = etf60.fmt_pct(profit_pct)
    row[12] = metrics.get("IS CAGR Projection", "")
    row[13] = etf60.spy_trade_pct(spy, entry, exit_date)
    row[14] = etf60.fmt_money(float(trade["pnl_dollar"]))
    row[15] = metrics.get("IS TIMAR1", "")
    row[16] = metrics.get("IS Max DD %", "")
    row[18] = "100.0%" if profit_pct > 0 else "0.0%"
    row[22] = 1
    row[23] = holding_days
    row[24] = holding_days
    row[25] = etf60.fmt_pct(profit_pct)
    row[27] = etf60.fmt_pct(profit_pct if profit_pct > 0 else 0.0)
    row[28] = etf60.fmt_pct(profit_pct)
    row[31] = etf60.fmt_pct(profit_pct) if profit_pct > 0 else ""
    return [etf60.clean(value) for value in row]


def main() -> int:
    stocks = stock_combined_frame()
    etfs = etf_frame()
    union = (
        pd.concat([stocks, etfs], ignore_index=True)
        .drop_duplicates("Condition", keep="first")
        .sort_values(["_cagr_projection", "_timar1", "Condition"], ascending=[False, False, True])
        .reset_index(drop=True)
    )
    branches = parse_union_branches(union)
    scores = dict(zip(union["Condition"], union["IS CAGR Projection"].map(etf60.number)))
    volumes = combined_volume_map()
    types = ticker_type_map(union)

    print(
        f"Combined Stocks + ETF system | stocks branches={len(stocks)} | ETF branches={len(etfs)} | "
        f"deduped union={len(union)}",
        flush=True,
    )
    print("Replaying union and selecting 1 trade/day by highest IS CAGR Projection.", flush=True)
    raw, curves, trades = cagrmod.load_with_progress_parallel(branches)
    raw["entry_date"] = pd.to_datetime(raw["entry_date"]).dt.normalize()
    raw["exit_date"] = pd.to_datetime(raw["exit_date"]).dt.normalize()
    raw = raw[raw["entry_date"].between(START, END)].copy()

    selected = cagrmod.choose_by_cagr_projection(raw, scores)
    overlap = raw.groupby("entry_date").size().sub(1)
    selected["overlap_count"] = selected["entry_date"].map(overlap).fillna(0).astype(int)

    used = set(selected["condition"])
    curves = {key: value for key, value in curves.items() if key in used}
    trades = {key: value for key, value in trades.items() if key in used}
    portfolio = engine.build_portfolio("Combined Stocks ETF CAGR Pro/S", selected, curves, trades)
    spy = engine.opt.load_spy_benchmark()
    last_date = min(pd.Timestamp(portfolio[0].index[-1]), END)
    branch_metrics = union.set_index("Condition").to_dict(orient="index")

    title = (
        "Combined Stocks + ETFs\n\n"
        "Stocks: Combined 3 CAGR/TIMAR Systems\n"
        "ETFs: IS CAGR Projection 60%+\n\n"
        "QS/RSI Exit | No MA | Minimum 40 IS Trades\n\n"
        f"1 Trade Per Day | {len(selected)} Unique Trades | {len(union)} Unique Branches\n\n"
        f"Stock Branches: {len(stocks)} | ETF Branches: {len(etfs)}\n\n"
        f"Actually Traded Branches: {selected['condition'].nunique()}\n\n"
        f"Overlapping Signals Counted: {int(selected['overlap_count'].sum()):,}\n\n"
        "$100k Fixed Total Capital per selected trade\n"
        "Selection: Highest IS CAGR Projection"
    )
    rows: list[list[object]] = [[title] + [""] * (WIDTH - 1), HEADERS]
    base_row = etf60.summary_row("2020-2026", selected, portfolio, spy, START, last_date)
    rows.append(base_row[:2] + [""] + base_row[2:])

    for year in range(last_date.year, START.year - 1, -1):
        year_start = pd.Timestamp(year, 1, 1)
        year_end = min(pd.Timestamp(year, 12, 31), last_date)
        base_row = etf60.summary_row(str(year), selected, portfolio, spy, year_start, year_end)
        rows.append(base_row[:2] + [""] + base_row[2:])
        max_month = year_end.month if year == last_date.year else 12
        for month in range(max_month, 0, -1):
            month_start = pd.Timestamp(year, month, 1)
            month_end = min(month_start + pd.offsets.MonthEnd(0), last_date)
            base_row = etf60.summary_row(month_start.strftime("%B").upper(), selected, portfolio, spy, month_start, month_end)
            rows.append(base_row[:2] + [""] + base_row[2:])
            dates = selected.loc[
                (selected["entry_date"].dt.year == year)
                & (selected["entry_date"].dt.month == month),
                "entry_date",
            ].sort_values(ascending=False)
            for dt in dates:
                trade = selected[selected["entry_date"].eq(dt)].iloc[0]
                rows.append(detail_row(trade, branch_metrics, volumes, types, spy))
        if year != START.year:
            rows.append([""] * WIDTH)

    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle).writerows(rows)

    print(f"Selected trades: {len(selected)}", flush=True)
    print(f"Actually traded branches: {selected['condition'].nunique()}", flush=True)
    print(f"Overlapping duplicate signals: {int(selected['overlap_count'].sum())}", flush=True)
    print(f"Wrote {OUTPUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
