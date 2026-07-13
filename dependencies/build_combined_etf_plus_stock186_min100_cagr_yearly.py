from __future__ import annotations

import csv
from pathlib import Path
import re
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import build_69etf_min30_cagr_projection_yearly_cagr_selection as cagrmod
import build_69etf_min60_cagr_projection_trade_log_exact_columns as etf60
import build_combined_stocks_etf_cagr_projection_trade_log as combo
import build_leverage_etfs_combos_same_layout_new_branches as engine


STOCK_186_SOURCE = ROOT / "Selected Stocks Combined - 186 Traded Branches IS OOS.csv"
OUTPUT = ROOT / "New Smaller Systems - ETF Plus Stock186 Min100 CAGR Projection Yearly.csv"
START = pd.Timestamp("2020-01-01")
END = pd.Timestamp("2026-12-31")
CONDITION_RE = re.compile(r"^(\d+)d RSI ([A-Z]+) LT(\d+)$")
WIDTH = len(etf60.HEADERS)


def number(value: object) -> float:
    text = str(value).replace("%", "").replace("$", "").replace(",", "").strip()
    return float(text) if text else 0.0


def stock_186_min100_frame() -> pd.DataFrame:
    if not STOCK_186_SOURCE.exists():
        raise RuntimeError(f"Missing stock 186 branch list: {STOCK_186_SOURCE}")
    frame = pd.read_csv(STOCK_186_SOURCE, dtype=str, keep_default_na=False)
    frame = frame[frame["Sample"].eq("IS")].copy()
    frame = frame[frame["CAGR % Projection"].map(number) >= 100.0].copy()
    frame = frame.drop_duplicates("Condition", keep="first")
    frame["Ticker"] = frame["Condition"].str.extract(CONDITION_RE.pattern)[1]
    frame["Period"] = frame["Condition"].str.extract(CONDITION_RE.pattern)[0].astype(int)
    frame["Threshold"] = frame["Condition"].str.extract(CONDITION_RE.pattern)[2].astype(int)
    frame["IS CAGR Projection"] = frame["CAGR % Projection"]
    frame["IS TIMAR1"] = frame["TIMAR1"]
    frame["_cagr_projection"] = frame["IS CAGR Projection"].map(number)
    frame["_timar1"] = frame["IS TIMAR1"].map(number)
    frame["Universe"] = "Stock"
    return frame.sort_values(["_cagr_projection", "_timar1", "Condition"], ascending=[False, False, True]).reset_index(drop=True)


def etf_min60_frame() -> pd.DataFrame:
    frame = etf60.load_branch_source().copy()
    frame["_cagr_projection"] = frame["IS CAGR Projection"].map(number)
    frame["_timar1"] = frame["IS TIMAR1"].map(number)
    frame["Universe"] = "ETF"
    return frame


def parse_branches(frame: pd.DataFrame) -> list[tuple[str, int, int]]:
    branches = []
    for condition in frame["Condition"]:
        match = CONDITION_RE.fullmatch(str(condition).strip())
        if not match:
            raise RuntimeError(f"Bad condition format: {condition}")
        period, ticker, threshold = match.groups()
        branches.append((ticker, int(period), int(threshold)))
    return branches


def summary_row(label: str, selected: pd.DataFrame, portfolio, spy: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> list[object]:
    return etf60.summary_row(label, selected, portfolio, spy, start, end)


def main() -> int:
    stocks = stock_186_min100_frame()
    etfs = etf_min60_frame()
    union = (
        pd.concat([stocks, etfs], ignore_index=True)
        .drop_duplicates("Condition", keep="first")
        .sort_values(["_cagr_projection", "_timar1", "Condition"], ascending=[False, False, True])
        .reset_index(drop=True)
    )
    branches = parse_branches(union)
    scores = dict(zip(union["Condition"], union["IS CAGR Projection"].map(number)))
    print(
        f"ETF + Stock186 Min100 CAGR system | stock branches={len(stocks)} | ETF branches={len(etfs)} | union={len(union)}",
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
    portfolio = engine.build_portfolio("ETF + Stock186 Min100 CAGR Pro/S", selected, curves, trades)
    spy = engine.opt.load_spy_benchmark()
    last_date = min(pd.Timestamp(portfolio[0].index[-1]), END)

    title = (
        "Combined ETFs + Stocks\n\n"
        "ETFs: IS CAGR Projection 60%+\n"
        "Stocks: 186 Traded Stock Branch List, filtered to IS CAGR Projection 100%+\n\n"
        "QS/RSI Exit | No MA | Minimum 40 IS Trades\n\n"
        f"1 Trade Per Day | {len(selected)} Unique Trades | {len(union)} Unique Branches\n\n"
        f"Stock Branches Used: {len(stocks)} | ETF Branches Used: {len(etfs)}\n\n"
        f"Actually Traded Branches: {selected['condition'].nunique()}\n\n"
        f"Overlapping Signals Counted: {int(selected['overlap_count'].sum()):,}\n\n"
        "$100k Fixed Total Capital per selected trade\n"
        "Selection: Highest IS CAGR Projection"
    )
    rows: list[list[object]] = [[title] + [""] * (WIDTH - 1), etf60.HEADERS]
    rows.append(summary_row("2020-2026", selected, portfolio, spy, START, last_date))
    rows.append([""] * WIDTH)
    for year in range(last_date.year, START.year - 1, -1):
        year_start = pd.Timestamp(year, 1, 1)
        year_end = min(pd.Timestamp(year, 12, 31), last_date)
        rows.append(summary_row(str(year), selected, portfolio, spy, year_start, year_end))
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
