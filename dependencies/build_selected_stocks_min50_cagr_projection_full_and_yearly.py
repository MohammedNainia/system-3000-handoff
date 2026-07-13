from __future__ import annotations

import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
import re
import sys
import time

import pandas as pd


ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import build_best1_selector_branches_min2_tim_qs_rsi as base
import build_69etf_min30_cagr_projection_yearly_cagr_selection as cagrmod
import build_69etf_min60_cagr_projection_no_timar_full_and_yearly as min60
import build_leverage_etfs_combos_same_layout_new_branches as engine


TICKERS = [
    "NVDA", "TSLA", "AAPL", "NFLX", "AMZN", "AMD", "BAC", "T", "F", "NOK",
    "GOOGL", "GOOG", "ITUB", "PCG", "FCX", "CMG", "MSFT", "AVGO", "TEVA",
    "CSCO", "PFE", "MU", "CMCSA", "INTC", "VALE", "WFC", "BMY", "GME",
    "ET", "M", "PBR", "RIG", "INFY", "BABA", "NOW", "LRCX", "ABEV",
    "WMT", "ANET", "META", "BBD", "DHR", "HPQ", "CSX", "KLAC", "CHRD",
    "CLF", "GGB", "XOM", "KMI", "HAL", "C", "LUMN", "KGC", "SLB", "VZ",
    "AR", "B", "RRC", "KO", "GE", "WMB", "JD", "ORCL", "JPM",
]

BRANCH_OUTPUT = ROOT / "selected_stocks_min50_is_cagr_projection_branch_list.csv"
OUTPUT = ROOT / "Selected Stocks - Min50 CAGR Projection Full and Yearly.csv"
START = pd.Timestamp("2020-01-01")
END = pd.Timestamp("2026-12-31")
IS_END = pd.Timestamp("2019-12-31")
OOS_START = pd.Timestamp("2020-01-01")
MIN_CAGR_PROJECTION = 50.0
MIN_IS_TRADES = 40
WORKERS = max(1, min(8, (os.cpu_count() or 4) - 1))
CONDITION_RE = re.compile(r"^(\d+)d RSI ([A-Z]+) LT(\d+)$")
WIDTH = 29


def number(value: object) -> float:
    return float(str(value).replace("%", "").replace("$", "").replace(",", "").strip())


def process_ticker(ticker: str):
    base.IS_END_DATE = IS_END
    base.OOS_START_DATE = OOS_START
    base.MIN_TRADES = MIN_IS_TRADES
    base.MIN_TIM = 0.0
    base.MAX_TIM = None
    base.MAX_DD_FILTER = 1_000_000.0
    candidates = base.build_candidate_rows(ticker, base.common_single_ticker_start())
    passing = []
    for row in candidates:
        cagr_projection = float(row["CAGR Projection"])
        if cagr_projection < MIN_CAGR_PROJECTION:
            continue
        passing.append(
            {
                "Condition": row["condition"],
                "Ticker": ticker,
                "Period": int(row["period"]),
                "Threshold": int(row["threshold"]),
                "Exit": "QS / RSI",
                "IS Profit %": f"{float(row['ProfitPctNum']):.1f}%",
                "IS CAGR Projection": f"{cagr_projection:.1f}%",
                "IS TIMAR1": round(float(row["TIMAR1"]), 2),
                "IS Win %": f"{float(row['WinPctNum']):.1f}%",
                "IS Max DD %": f"{float(row['_max_dd_pct_num']):.1f}%",
                "IS Total Trades": int(row["_total_trades_num"]),
            }
        )
    return ticker, len(candidates), passing


def build_branch_list() -> pd.DataFrame:
    if BRANCH_OUTPUT.exists():
        frame = pd.read_csv(BRANCH_OUTPUT, dtype=str, keep_default_na=False)
        frame = frame[
            (frame["IS CAGR Projection"].map(number) >= MIN_CAGR_PROJECTION)
            & (frame["IS Total Trades"].map(number) >= MIN_IS_TRADES)
        ].copy()
        frame = frame.drop_duplicates("Condition", keep="first")
        frame["_score"] = frame["IS CAGR Projection"].map(number)
        frame = frame.sort_values(["_score", "Condition"], ascending=[False, True]).drop(columns="_score")
        if "IS CAGR Projection Rank" in frame.columns:
            frame = frame.drop(columns=["IS CAGR Projection Rank"])
        frame.insert(0, "IS CAGR Projection Rank", range(1, len(frame) + 1))
        frame.to_csv(BRANCH_OUTPUT, index=False, encoding="utf-8-sig")
        print(f"Reused branch list: {len(frame)} branches | {frame['Ticker'].nunique()} stocks", flush=True)
        return frame

    started = time.time()
    completed = {}
    print(
        f"Scanning {len(TICKERS)} stocks | IS CAGR Projection >= {MIN_CAGR_PROJECTION:.0f}% | "
        f"min {MIN_IS_TRADES} IS trades | workers={WORKERS}",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(process_ticker, ticker): ticker for ticker in TICKERS}
        done = 0
        for future in as_completed(futures):
            ticker, candidates, passing = future.result()
            completed[ticker] = passing
            done += 1
            elapsed = time.time() - started
            eta = elapsed / done * (len(TICKERS) - done)
            print(
                f"[SCAN {done}/{len(TICKERS)}] {ticker} | candidates={candidates} | pass={len(passing)} "
                f"| elapsed={elapsed/60:.1f}m | ETA={eta/60:.1f}m",
                flush=True,
            )

    rows = []
    for ticker in TICKERS:
        rows.extend(completed.get(ticker, []))
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError("No branches passed the filters.")
    frame = frame.drop_duplicates("Condition", keep="first")
    frame["_score"] = frame["IS CAGR Projection"].map(number)
    frame = frame.sort_values(["_score", "Condition"], ascending=[False, True]).drop(columns="_score")
    frame.insert(0, "IS CAGR Projection Rank", range(1, len(frame) + 1))
    frame.to_csv(BRANCH_OUTPUT, index=False, encoding="utf-8-sig")
    print(f"Passing unique branches: {len(frame)} | stocks with passing branches: {frame['Ticker'].nunique()}", flush=True)
    print(f"Wrote {BRANCH_OUTPUT}", flush=True)
    return frame


def parse_branches(frame: pd.DataFrame):
    branches = []
    for condition in frame["Condition"]:
        match = CONDITION_RE.fullmatch(condition)
        if not match:
            raise RuntimeError(f"Bad condition format: {condition}")
        period, ticker, threshold = match.groups()
        branches.append((ticker, int(period), int(threshold)))
    return branches


def summary_row(label: str, selected: pd.DataFrame, portfolio, spy: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> list[object]:
    row = min60.summary_row(label, selected, portfolio, spy, start, end)
    return row[:WIDTH]


def main() -> int:
    branch_frame = build_branch_list()
    branches = parse_branches(branch_frame)
    scores = dict(zip(branch_frame["Condition"], branch_frame["IS CAGR Projection"].map(number)))
    print(f"Replaying {len(branches)} branches; selecting by highest IS CAGR Projection", flush=True)
    raw, curves, trades = cagrmod.load_with_progress_parallel(branches)
    raw["entry_date"] = pd.to_datetime(raw["entry_date"]).dt.normalize()
    raw["exit_date"] = pd.to_datetime(raw["exit_date"]).dt.normalize()
    raw = raw[raw["entry_date"].between(START, END)].copy()
    print(f"OOS signal rows: {len(raw):,}", flush=True)

    selected = cagrmod.choose_by_cagr_projection(raw, scores)
    overlap = raw.groupby("entry_date").size().sub(1)
    selected["overlap_count"] = selected["entry_date"].map(overlap).fillna(0).astype(int)

    used = set(selected["condition"])
    curves = {key: value for key, value in curves.items() if key in used}
    trades = {key: value for key, value in trades.items() if key in used}
    portfolio = engine.build_portfolio("Selected Stocks Min50 CAGR Projection", selected, curves, trades)
    spy = engine.opt.load_spy_benchmark()
    last_date = min(pd.Timestamp(portfolio[0].index[-1]), END)

    title = (
        "Selected Stocks System\n\n"
        "IS CAGR Projection 50%+ | Minimum 40 IS Trades\n\n"
        "QS/RSI Exit | No MA\n\n"
        f"1 Trade Per Day | {len(selected)} Unique Trades | {len(branch_frame)} Unique Branches\n\n"
        f"Actually Traded Branches: {selected['condition'].nunique()}\n\n"
        f"Overlapping Signals Counted: {int(selected['overlap_count'].sum()):,}\n\n"
        "$100k Fixed Total Capital per selected trade\n"
        "Selection: Highest IS CAGR Projection"
    )
    rows = [[title] + [""] * (WIDTH - 1), min60.header_row()]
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

    print(f"Selected OOS trades: {len(selected)}", flush=True)
    print(f"Unique branches: {len(branch_frame)}", flush=True)
    print(f"Actually traded branches: {selected['condition'].nunique()}", flush=True)
    print(f"Overlapping duplicate signals: {int(selected['overlap_count'].sum())}", flush=True)
    print(f"Wrote {OUTPUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
