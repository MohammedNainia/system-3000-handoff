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
import build_combined_etf_plus_stock186_min100_cagr_yearly as base_system
import build_combined_etf_plus_stock186_min100_cagr_yearly_2x_lowdd_stocks as leverage_helper
import build_leverage_etfs_combos_same_layout_new_branches as engine


OUTPUT = ROOT / "New Smaller Systems - ETF Plus Stock186 Min120 CAGR Projection Yearly 2x LowDD Stocks.csv"
START = base_system.START
END = base_system.END
WIDTH = base_system.WIDTH
MIN_STOCK_CAGR_PROJECTION = 120.0


def stock_186_min120_frame() -> pd.DataFrame:
    if not base_system.STOCK_186_SOURCE.exists():
        raise RuntimeError(f"Missing stock 186 branch list: {base_system.STOCK_186_SOURCE}")
    frame = pd.read_csv(base_system.STOCK_186_SOURCE, dtype=str, keep_default_na=False)
    frame = frame[frame["Sample"].eq("IS")].copy()
    frame = frame[frame["CAGR % Projection"].map(base_system.number) >= MIN_STOCK_CAGR_PROJECTION].copy()
    frame = frame.drop_duplicates("Condition", keep="first")
    frame["Ticker"] = frame["Condition"].str.extract(base_system.CONDITION_RE.pattern)[1]
    frame["Period"] = frame["Condition"].str.extract(base_system.CONDITION_RE.pattern)[0].astype(int)
    frame["Threshold"] = frame["Condition"].str.extract(base_system.CONDITION_RE.pattern)[2].astype(int)
    frame["IS CAGR Projection"] = frame["CAGR % Projection"]
    frame["IS TIMAR1"] = frame["TIMAR1"]
    frame["_cagr_projection"] = frame["IS CAGR Projection"].map(base_system.number)
    frame["_timar1"] = frame["IS TIMAR1"].map(base_system.number)
    frame["Universe"] = "Stock"
    frame["IS Max DD Num"] = frame["Max DD %"].map(base_system.number)
    frame["Leverage Multiplier"] = frame["IS Max DD Num"].lt(10.0).map({True: 2.0, False: 1.0})
    frame["Adjusted IS CAGR Projection"] = frame["_cagr_projection"] * frame["Leverage Multiplier"]
    frame["Adjusted IS TIMAR1"] = frame["_timar1"] * frame["Leverage Multiplier"]
    frame["IS CAGR Projection"] = frame["Adjusted IS CAGR Projection"].map(lambda value: f"{value:.1f}%")
    frame["_cagr_projection"] = frame["Adjusted IS CAGR Projection"]
    frame["_timar1"] = frame["Adjusted IS TIMAR1"]
    return frame.sort_values(["_cagr_projection", "_timar1", "Condition"], ascending=[False, False, True]).reset_index(drop=True)


def main() -> int:
    stocks = stock_186_min120_frame()
    etfs = base_system.etf_min60_frame()
    union = (
        pd.concat([stocks, etfs], ignore_index=True)
        .drop_duplicates("Condition", keep="first")
        .sort_values(["_cagr_projection", "_timar1", "Condition"], ascending=[False, False, True])
        .reset_index(drop=True)
    )
    branches = base_system.parse_branches(union)
    scores = dict(zip(union["Condition"], union["IS CAGR Projection"].map(base_system.number)))
    leverage_map = {
        str(row["Condition"]): float(row.get("Leverage Multiplier", 1.0))
        for _, row in stocks.iterrows()
    }
    leveraged_count = sum(1 for value in leverage_map.values() if value == 2.0)
    print(
        f"ETF + Stock186 Min120 CAGR with 2x low-DD stocks | stock branches={len(stocks)} "
        f"| 2x stock branches={leveraged_count} | ETF branches={len(etfs)} | union={len(union)}",
        flush=True,
    )
    print("Selection uses adjusted IS CAGR Projection after 2x leverage.", flush=True)
    raw, curves, trades = cagrmod.load_with_progress_parallel(branches)
    raw["entry_date"] = pd.to_datetime(raw["entry_date"]).dt.normalize()
    raw["exit_date"] = pd.to_datetime(raw["exit_date"]).dt.normalize()
    raw = raw[raw["entry_date"].between(START, END)].copy()
    curves, trades, raw = leverage_helper.leverage_components(curves, trades, raw, leverage_map)
    selected = cagrmod.choose_by_cagr_projection(raw, scores)
    overlap = raw.groupby("entry_date").size().sub(1)
    selected["overlap_count"] = selected["entry_date"].map(overlap).fillna(0).astype(int)

    used = set(selected["condition"])
    curves = {key: value for key, value in curves.items() if key in used}
    trades = {key: value for key, value in trades.items() if key in used}
    portfolio = engine.build_portfolio("ETF + Stock186 Min120 CAGR Pro/S 2x LowDD Stocks", selected, curves, trades)
    spy = engine.opt.load_spy_benchmark()
    last_date = min(pd.Timestamp(portfolio[0].index[-1]), END)

    title = (
        "ETFs LEV and Non Lev+\n"
        "Stocks BR With At Least CAGR Projection 120%+\n"
        "2x Lev Stocks BR with less than 10 IS Max DD\n\n"
        "ETFs: IS CAGR Projection 60%+\n"
        "Stocks: 186 Traded Stock Branch List, filtered to IS CAGR Projection 120%+\n\n"
        "QS/RSI Exit | No MA | Minimum 40 IS Trades\n\n"
        f"1 Trade Per Day | {len(selected)} Unique Trades | {len(union)} Unique Branches\n\n"
        f"Stock Branches Used: {len(stocks)} | 2x Stock Branches: {leveraged_count} | ETF Branches Used: {len(etfs)}\n\n"
        f"Actually Traded Branches: {selected['condition'].nunique()}\n\n"
        f"Overlapping Signals Counted: {int(selected['overlap_count'].sum()):,}\n\n"
        "$100k Fixed Total Capital per selected trade\n"
        "Selection: Highest adjusted IS CAGR Projection"
    )
    rows: list[list[object]] = [[title] + [""] * (WIDTH - 1), etf60.HEADERS]
    rows.append(base_system.summary_row("2020-2026", selected, portfolio, spy, START, last_date))
    rows.append([""] * WIDTH)
    for year in range(last_date.year, START.year - 1, -1):
        year_start = pd.Timestamp(year, 1, 1)
        year_end = min(pd.Timestamp(year, 12, 31), last_date)
        rows.append(base_system.summary_row(str(year), selected, portfolio, spy, year_start, year_end))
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
