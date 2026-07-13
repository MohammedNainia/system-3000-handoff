from __future__ import annotations

import csv
import os
from pathlib import Path
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parent
DEPS = ROOT / "dependencies"
MB_SCRIPTS = ROOT.parent / "Automation Code" / "MB Systems" / "matrix_bt" / "scripts"
LEGACY_DATA = ROOT.parent / "Automation Code" / "MB Systems" / "matrix_bt" / "data"
if "RUN_DATA_DIR" not in os.environ:
    os.environ["RUN_DATA_DIR"] = str(LEGACY_DATA if LEGACY_DATA.exists() else ROOT / "data")
if str(MB_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(MB_SCRIPTS))
if str(DEPS) not in sys.path:
    sys.path.insert(0, str(DEPS))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import build_69etf_direct_min30profit_min3timar_branches as universe
import build_69etf_min30_cagr_projection_yearly_cagr_selection as cagrmod
import build_69etf_min60_cagr_projection_no_timar_full_and_yearly as min60
import build_69etf_min60_cagr_projection_trade_log_exact_columns as exact
import build_combined_etf_plus_stock186_min100_cagr_yearly_2x_lowdd_stocks as leverage_helper
import build_etf_min60_combined_trade_log_with_new_metrics as metric_layout
import build_leverage_etfs_combos_same_layout_new_branches as engine


OUTPUT = ROOT / "System 3000 - Original ETFs TIMAR2 NonLev 2x CAGR60 ISDD12 Months Days.csv"
START = min60.START
END = min60.END
CAGR_2X_THRESHOLD = 60.0
DD_THRESHOLD = 12.0
MIN_TIMAR1 = 2.0
HEADERS = metric_layout.HEADERS
WIDTH = metric_layout.WIDTH


def number(value: object) -> float:
    text = str(value).replace("%", "").replace("$", "").replace(",", "").strip()
    return float(text) if text else 0.0


def build_inputs():
    leveraged = set(universe.LONG_LEVERAGED)
    branch_frame = min60.build_branch_list().copy()
    branch_frame["Is Leveraged ETF"] = branch_frame["Ticker"].astype(str).str.upper().isin(leveraged)
    branch_frame = branch_frame[
        branch_frame["Is Leveraged ETF"] | (branch_frame["IS TIMAR1"].map(number) >= MIN_TIMAR1)
    ].copy()
    branch_frame["IS Max DD Num"] = branch_frame["IS Max DD %"].map(number)
    branch_frame["IS CAGR Projection Num"] = branch_frame["IS CAGR Projection"].map(number)

    leverage_mask = (
        (~branch_frame["Is Leveraged ETF"])
        & branch_frame["IS CAGR Projection Num"].ge(CAGR_2X_THRESHOLD)
        & branch_frame["IS Max DD Num"].le(DD_THRESHOLD)
    )
    leverage_map = {str(condition): 1.0 for condition in branch_frame["Condition"]}
    for condition in branch_frame.loc[leverage_mask, "Condition"].astype(str):
        leverage_map[condition] = 2.0

    branches, original_scores = min60.load_branches(branch_frame)
    return branch_frame, branches, original_scores, leverage_mask, leverage_map


def leveraged_detail_frame(selected: pd.DataFrame, leverage_map: dict[str, float]) -> pd.DataFrame:
    out = selected.copy()
    mult = out["condition"].map(leverage_map).fillna(1.0).astype(float)
    if "pnl_pct" in out.columns:
        out["pnl_pct"] = pd.to_numeric(out["pnl_pct"], errors="coerce").fillna(0.0) * mult
    if "pnl_dollar" in out.columns:
        out["pnl_dollar"] = pd.to_numeric(out["pnl_dollar"], errors="coerce").fillna(0.0) * mult
    return out


def main() -> int:
    branch_frame, branches, original_scores, leverage_mask, leverage_map = build_inputs()
    print(
        f"System 3000 month/day build | branches={len(branch_frame)} | "
        f"2x eligible nonlev={int(leverage_mask.sum())}",
        flush=True,
    )

    raw, curves, trades = cagrmod.load_with_progress_parallel(branches)
    raw["entry_date"] = pd.to_datetime(raw["entry_date"]).dt.normalize()
    raw["exit_date"] = pd.to_datetime(raw["exit_date"]).dt.normalize()
    raw = raw[raw["entry_date"].between(START, END)].copy()

    selected = cagrmod.choose_by_cagr_projection(raw, original_scores)
    overlap = raw.groupby("entry_date").size().sub(1)
    selected["overlap_count"] = selected["entry_date"].map(overlap).fillna(0).astype(int)
    selected_detail = leveraged_detail_frame(selected, leverage_map)

    selected_2x_count = int(selected["condition"].map(leverage_map).fillna(1.0).eq(2.0).sum())
    curves, trades, raw = leverage_helper.leverage_components(curves, trades, raw, leverage_map)

    used = set(selected["condition"])
    curves = {key: value for key, value in curves.items() if key in used}
    trades = {key: value for key, value in trades.items() if key in used}
    portfolio = engine.build_portfolio("System 3000", selected, curves, trades)
    spy = engine.opt.load_spy_benchmark()
    last_date = min(pd.Timestamp(portfolio[0].index[-1]), END)
    branch_metrics = branch_frame.set_index("Condition").to_dict(orient="index")
    volume_map = exact.load_volume_map()

    title = (
        "System 3000\n\n"
        "Original ETFs Only\n\n"
        "Lev + Non-Lev ETFs\n\n"
        "IS CAGR Projection 60%+\n\n"
        f"IS TIMAR1 {MIN_TIMAR1:g}+ Strictly On Non-Lev\n\n"
        f"2x Lev non-lev branches with at least {CAGR_2X_THRESHOLD:g}% IS CAGR Projection "
        f"and {DD_THRESHOLD:g}% IS Max DD\n\n"
        "QS/RSI Exit | No MA | 1 Trade Per Day\n\n"
        f"1 Trade Per Day | {len(selected)} Unique Trades | {len(branch_frame)} Unique Branches\n\n"
        f"Selected Trades Receiving 2x Overlay: {selected_2x_count}\n\n"
        f"Actually Traded Branches: {selected['condition'].nunique()}\n\n"
        f"Overlapping Signals Counted: {int(selected['overlap_count'].sum()):,}\n\n"
        "$100k Fixed Total Capital per selected trade\n"
        "Selection: Highest IS CAGR Projection"
    )

    rows: list[list[object]] = [[title] + [""] * (WIDTH - 1), HEADERS]
    rows.append(
        metric_layout.transform_row(
            exact.summary_row("2020-2026", selected, portfolio, spy, START, last_date),
            selected,
            portfolio[0],
            START,
            last_date,
        )
    )
    rows.append([""] * WIDTH)

    for year in range(last_date.year, START.year - 1, -1):
        year_start = pd.Timestamp(year, 1, 1)
        year_end = min(pd.Timestamp(year, 12, 31), last_date)
        rows.append(
            metric_layout.transform_row(
                exact.summary_row(str(year), selected, portfolio, spy, year_start, year_end),
                selected,
                portfolio[0],
                year_start,
                year_end,
            )
        )

        max_month = year_end.month if year == last_date.year else 12
        for month in range(max_month, 0, -1):
            month_start = pd.Timestamp(year, month, 1)
            month_end = min(month_start + pd.offsets.MonthEnd(0), last_date)
            month_trades = selected_detail[
                (selected_detail["entry_date"].dt.year == year)
                & (selected_detail["entry_date"].dt.month == month)
            ].sort_values(["entry_date", "condition"], ascending=[False, True])
            if month_trades.empty:
                continue

            rows.append(
                metric_layout.transform_row(
                    exact.summary_row(month_start.strftime("%B").upper(), selected, portfolio, spy, month_start, month_end),
                    selected,
                    portfolio[0],
                    month_start,
                    month_end,
                )
            )
            for _, trade in month_trades.iterrows():
                rows.append(metric_layout.transform_row(exact.detail_row(trade, branch_metrics, volume_map, spy)))

        if year != START.year:
            rows.append([""] * WIDTH)

    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle).writerows(rows)

    print(f"Selected trades: {len(selected)}", flush=True)
    print(f"Selected trades receiving 2x overlay: {selected_2x_count}", flush=True)
    print(f"Actually traded branches: {selected['condition'].nunique()}", flush=True)
    print(f"Overlapping duplicate signals: {int(selected['overlap_count'].sum())}", flush=True)
    print(f"Wrote {OUTPUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
