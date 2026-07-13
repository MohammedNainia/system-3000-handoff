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
import build_leverage_etfs_combos_same_layout_new_branches as engine


OUTPUT = ROOT / "New Smaller Systems - ETF Plus Stock186 Min100 CAGR Projection Yearly 2x LowDD Stocks.csv"
START = base_system.START
END = base_system.END
WIDTH = base_system.WIDTH


def leveraged_stock_frame() -> pd.DataFrame:
    frame = base_system.stock_186_min100_frame().copy()
    frame["IS Max DD Num"] = frame["Max DD %"].map(base_system.number)
    frame["Leverage Multiplier"] = frame["IS Max DD Num"].lt(10.0).map({True: 2.0, False: 1.0})
    frame["Adjusted IS CAGR Projection"] = frame["_cagr_projection"] * frame["Leverage Multiplier"]
    frame["Adjusted IS TIMAR1"] = frame["_timar1"] * frame["Leverage Multiplier"]
    frame["IS CAGR Projection"] = frame["Adjusted IS CAGR Projection"].map(lambda value: f"{value:.1f}%")
    frame["_cagr_projection"] = frame["Adjusted IS CAGR Projection"]
    frame["_timar1"] = frame["Adjusted IS TIMAR1"]
    return frame


def leverage_components(
    curves: dict[str, pd.Series],
    trades: dict[str, pd.DataFrame],
    raw: pd.DataFrame,
    leverage_map: dict[str, float],
) -> tuple[dict[str, pd.Series], dict[str, pd.DataFrame], pd.DataFrame]:
    curves = dict(curves)
    trades = {key: value.copy() for key, value in trades.items()}
    raw = raw.copy()
    for condition, multiplier in leverage_map.items():
        if multiplier == 1.0:
            continue
        if condition in curves:
            curves[condition] = (curves[condition].astype(float) * multiplier).rename(condition)
        if condition in trades:
            if "pnl_dollar" in trades[condition].columns:
                trades[condition]["pnl_dollar"] = pd.to_numeric(trades[condition]["pnl_dollar"], errors="coerce").fillna(0.0) * multiplier
            if "pnl_pct" in trades[condition].columns:
                trades[condition]["pnl_pct"] = pd.to_numeric(trades[condition]["pnl_pct"], errors="coerce").fillna(0.0) * multiplier
        mask = raw["condition"].eq(condition)
        raw.loc[mask, "pnl_dollar"] = pd.to_numeric(raw.loc[mask, "pnl_dollar"], errors="coerce").fillna(0.0) * multiplier
        raw.loc[mask, "pnl_pct"] = pd.to_numeric(raw.loc[mask, "pnl_pct"], errors="coerce").fillna(0.0) * multiplier
    return curves, trades, raw


def main() -> int:
    stocks = leveraged_stock_frame()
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
        f"ETF + Stock186 Min100 CAGR with 2x low-DD stocks | stock branches={len(stocks)} "
        f"| 2x stock branches={leveraged_count} | ETF branches={len(etfs)} | union={len(union)}",
        flush=True,
    )
    print("Selection uses adjusted IS CAGR Projection after 2x leverage.", flush=True)
    raw, curves, trades = cagrmod.load_with_progress_parallel(branches)
    raw["entry_date"] = pd.to_datetime(raw["entry_date"]).dt.normalize()
    raw["exit_date"] = pd.to_datetime(raw["exit_date"]).dt.normalize()
    raw = raw[raw["entry_date"].between(START, END)].copy()
    curves, trades, raw = leverage_components(curves, trades, raw, leverage_map)
    selected = cagrmod.choose_by_cagr_projection(raw, scores)
    overlap = raw.groupby("entry_date").size().sub(1)
    selected["overlap_count"] = selected["entry_date"].map(overlap).fillna(0).astype(int)

    used = set(selected["condition"])
    curves = {key: value for key, value in curves.items() if key in used}
    trades = {key: value for key, value in trades.items() if key in used}
    portfolio = engine.build_portfolio("ETF + Stock186 Min100 CAGR Pro/S 2x LowDD Stocks", selected, curves, trades)
    spy = engine.opt.load_spy_benchmark()
    last_date = min(pd.Timestamp(portfolio[0].index[-1]), END)

    title = (
        "Combined ETFs + Stocks\n\n"
        "ETFs: IS CAGR Projection 60%\n"
        "Stocks: 186 Traded Stock Branch List, filtered to IS CAGR Projection 100%+\n"
        "Stock Leverage Rule: IS Max DD below 10% gets 2x leverage\n\n"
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
