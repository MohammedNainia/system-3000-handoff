from __future__ import annotations

import csv
from pathlib import Path
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import add_extra_metrics_to_7_10_etfs_stocks_log as extra_metrics
import build_69etf_min30_cagr_projection_yearly_cagr_selection as cagrmod
import build_69etf_min60_cagr_projection_trade_log_exact_columns as exact
import build_leverage_etfs_combos_same_layout_new_branches as engine


OUTPUT = ROOT / "New Smaller Systems - ETF Min60 CAGR Projection Combined Trade Log Added Metrics.csv"


def output_headers() -> list[str]:
    headers = []
    for header in exact.HEADERS:
        if header == "Trade EFF x CAGR 100%":
            continue
        headers.append(header)
        if header == "Total Trades":
            headers.extend(extra_metrics.NEW_COLUMNS)
    return headers


HEADERS = output_headers()
WIDTH = len(HEADERS)


def transform_row(
    old: list[object],
    selected: pd.DataFrame | None = None,
    equity: pd.Series | None = None,
    stats_start: pd.Timestamp | None = None,
    stats_end: pd.Timestamp | None = None,
) -> list[object]:
    row = list(old) + [""] * (len(exact.HEADERS) - len(old))
    out = []
    for index, header in enumerate(exact.HEADERS):
        if header == "Trade EFF x CAGR 100%":
            continue
        out.append(row[index])
        if header == "Total Trades":
            if selected is not None and equity is not None and stats_start is not None and stats_end is not None:
                out.extend(extra_metrics.period_stats(selected, equity, stats_start, stats_end))
            else:
                out.extend([""] * len(extra_metrics.NEW_COLUMNS))
    out.extend([""] * (WIDTH - len(out)))
    return out[:WIDTH]


def main() -> int:
    branch_frame = exact.load_branch_source()
    volume_map = exact.load_volume_map()
    branches = exact.parse_branches(branch_frame)
    scores = dict(zip(branch_frame["Condition"], branch_frame["IS CAGR Projection"].map(exact.number)))

    print(f"Combined ETF system: IS CAGR Projection 60%+ | branches={len(branch_frame)} | ETFs={branch_frame['Ticker'].nunique()}", flush=True)
    print("Replaying branches and selecting 1 trade per day by highest IS CAGR Projection.", flush=True)
    raw, curves, trades = cagrmod.load_with_progress_parallel(branches)
    raw["entry_date"] = pd.to_datetime(raw["entry_date"]).dt.normalize()
    raw["exit_date"] = pd.to_datetime(raw["exit_date"]).dt.normalize()
    raw = raw[raw["entry_date"].between(exact.START, exact.END)].copy()

    selected = cagrmod.choose_by_cagr_projection(raw, scores)
    overlap = raw.groupby("entry_date").size().sub(1)
    selected["overlap_count"] = selected["entry_date"].map(overlap).fillna(0).astype(int)

    used = set(selected["condition"])
    curves = {key: value for key, value in curves.items() if key in used}
    trades = {key: value for key, value in trades.items() if key in used}
    portfolio = engine.build_portfolio("ETF Min60 CAGR Projection Combined", selected, curves, trades)
    spy = engine.opt.load_spy_benchmark()
    last_date = min(pd.Timestamp(portfolio[0].index[-1]), exact.END)
    branch_metrics = branch_frame.set_index("Condition").to_dict(orient="index")

    title = (
        "Long-Leverage + Non-Leveraged ETFs\n\n"
        "IS CAGR Projection 60%+\n"
        "CAGR Projection Selection\n\n"
        "QS/RSI Exit | No MA | Minimum 40 IS Trades\n\n"
        f"1 Trade Per Day | {len(selected)} Unique Trades | {len(branch_frame)} Unique Branches\n\n"
        f"ETFs with Passing Branches: {branch_frame['Ticker'].nunique()}\n\n"
        f"Actually Traded Branches: {selected['condition'].nunique()}\n\n"
        f"Overlapping Signals Counted: {int(selected['overlap_count'].sum()):,}\n\n"
        "$100k Fixed Total Capital per selected trade\n"
        "Selection: Highest IS CAGR Projection"
    )

    rows: list[list[object]] = [[title] + [""] * (WIDTH - 1), HEADERS]
    rows.append(
        transform_row(
            exact.summary_row("2020-2026", selected, portfolio, spy, exact.START, last_date),
            selected,
            portfolio[0],
            exact.START,
            last_date,
        )
    )

    for year in range(last_date.year, exact.START.year - 1, -1):
        year_start = pd.Timestamp(year, 1, 1)
        year_end = min(pd.Timestamp(year, 12, 31), last_date)
        rows.append(
            transform_row(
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
            rows.append(
                transform_row(
                    exact.summary_row(month_start.strftime("%B").upper(), selected, portfolio, spy, month_start, month_end),
                    selected,
                    portfolio[0],
                    month_start,
                    month_end,
                )
            )
            dates = selected.loc[
                (selected["entry_date"].dt.year == year) & (selected["entry_date"].dt.month == month),
                "entry_date",
            ].sort_values(ascending=False)
            for dt in dates:
                trade = selected[selected["entry_date"].eq(dt)].iloc[0]
                rows.append(transform_row(exact.detail_row(trade, branch_metrics, volume_map, spy)))
        if year != exact.START.year:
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
