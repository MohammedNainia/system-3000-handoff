from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import os
from pathlib import Path
import re
import sys
import time

import pandas as pd


ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import build_3324branch_oos_ps_trade_log as replay
import build_69etf_direct_min30profit_min3timar_branches as universe
import build_best1_selector_branches_min2_tim_qs_rsi as base
import build_core_metrics_ps_trade_log as layout
import build_leverage_etfs_combos_same_layout_new_branches as engine


BRANCH_OUTPUT = ROOT / "69etf_direct_min30_is_cagr_projection_branch_list.csv"
OUTPUT = ROOT / "New Smaller Systems - 69 ETF Min30 IS CAGR Projection Yearly CAGRP Selection.csv"
START = pd.Timestamp("2020-01-01")
END = pd.Timestamp("2026-12-31")
IS_END = pd.Timestamp("2019-12-31")
OOS_START = pd.Timestamp("2020-01-01")
MIN_CAGR_PROJECTION = 30.0
MIN_TIMAR1 = 3.0
WORKERS = max(1, min(8, (os.cpu_count() or 4) - 1))
CONDITION_RE = re.compile(r"^(\d+)d RSI ([A-Z]+) LT(\d+)$")
WIDTH = 29


def number(value: object) -> float:
    return float(str(value).replace("%", "").replace("$", "").replace(",", "").strip())


def clean(value: object) -> object:
    text = str(value).strip().lower()
    return "" if text in {"inf", "-inf", "infinity", "-infinity", "nan"} else value


def process_ticker(ticker: str):
    base.IS_END_DATE = IS_END
    base.OOS_START_DATE = OOS_START
    base.MIN_TRADES = 40
    base.MIN_TIM = 0.0
    base.MAX_TIM = None
    base.MAX_DD_FILTER = 1_000_000.0
    candidates = base.build_candidate_rows(ticker, base.common_single_ticker_start())
    passing = []
    for row in candidates:
        cagr_projection = float(row["CAGR Projection"])
        timar1 = float(row["TIMAR1"])
        if cagr_projection < MIN_CAGR_PROJECTION or timar1 < MIN_TIMAR1:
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
                "IS TIMAR1": round(timar1, 2),
                "IS Win %": f"{float(row['WinPctNum']):.1f}%",
                "IS Max DD %": f"{float(row['_max_dd_pct_num']):.1f}%",
                "IS Total Trades": int(row["_total_trades_num"]),
            }
        )
    return ticker, len(candidates), passing


def filter_existing_branch_list(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"Condition", "Ticker", "Period", "Threshold", "IS CAGR Projection", "IS TIMAR1"}
    missing = required - set(frame.columns)
    if missing:
        raise RuntimeError(f"Existing branch list is missing columns: {sorted(missing)}")
    frame = frame.copy()
    frame["_cagr_projection"] = frame["IS CAGR Projection"].map(number)
    frame["_timar1"] = frame["IS TIMAR1"].map(number)
    frame = frame[
        (frame["_cagr_projection"] >= MIN_CAGR_PROJECTION)
        & (frame["_timar1"] >= MIN_TIMAR1)
    ].copy()
    frame = frame.drop_duplicates("Condition", keep="first")
    frame = frame.sort_values(
        ["_cagr_projection", "Condition"], ascending=[False, True]
    ).drop(columns=["_cagr_projection", "_timar1"])
    if "IS CAGR Projection Rank" in frame.columns:
        frame = frame.drop(columns=["IS CAGR Projection Rank"])
    frame.insert(0, "IS CAGR Projection Rank", range(1, len(frame) + 1))
    return frame


def build_branch_list() -> pd.DataFrame:
    if BRANCH_OUTPUT.exists():
        existing = pd.read_csv(BRANCH_OUTPUT, dtype=str, keep_default_na=False)
        if not existing.empty:
            frame = filter_existing_branch_list(existing)
            frame.to_csv(BRANCH_OUTPUT, index=False, encoding="utf-8-sig")
            print(
                f"Reused existing branch list and applied filters: "
                f"IS CAGR Projection >= {MIN_CAGR_PROJECTION:.0f}% and IS TIMAR1 >= {MIN_TIMAR1:.0f}",
                flush=True,
            )
            print(f"Passing unique branches: {len(frame)}", flush=True)
            print(f"ETFs with passing branches: {frame['Ticker'].nunique()}", flush=True)
            print(f"Wrote {BRANCH_OUTPUT}", flush=True)
            return frame

    tickers = list(dict.fromkeys(universe.LONG_LEVERAGED + universe.nonlev_tickers()))
    if len(tickers) != 69:
        raise RuntimeError(f"Expected 69 unique ETFs, found {len(tickers)}")
    started = time.time()
    completed = {}
    print(
        f"Scanning {len(tickers)} ETFs for IS CAGR Projection >= {MIN_CAGR_PROJECTION:.0f}% "
        f"and IS TIMAR1 >= {MIN_TIMAR1:.0f} | workers={WORKERS}",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(process_ticker, ticker): ticker for ticker in tickers}
        done = 0
        for future in as_completed(futures):
            ticker, candidates, passing = future.result()
            completed[ticker] = passing
            done += 1
            elapsed = time.time() - started
            eta = elapsed / done * (len(tickers) - done)
            print(
                f"[{done}/{len(tickers)}] {ticker} | candidates={candidates} | pass={len(passing)}"
                f" | elapsed={elapsed/60:.1f}m | ETA={eta/60:.1f}m",
                flush=True,
            )
    rows = []
    for ticker in tickers:
        rows.extend(completed[ticker])
    frame = pd.DataFrame(rows).drop_duplicates("Condition", keep="first")
    frame["_score"] = frame["IS CAGR Projection"].map(number)
    frame = frame.sort_values(["_score", "Condition"], ascending=[False, True]).drop(columns="_score")
    frame.insert(0, "IS CAGR Projection Rank", range(1, len(frame) + 1))
    frame.to_csv(BRANCH_OUTPUT, index=False, encoding="utf-8-sig")
    print(f"Passing unique branches: {len(frame)}", flush=True)
    print(f"ETFs with passing branches: {frame['Ticker'].nunique()}", flush=True)
    print(f"Wrote {BRANCH_OUTPUT}", flush=True)
    return frame


def load_branches(frame: pd.DataFrame):
    scores = dict(zip(frame["Condition"], frame["IS CAGR Projection"].map(number)))
    branches = []
    for condition in frame["Condition"]:
        period, ticker, threshold = CONDITION_RE.fullmatch(condition).groups()
        branches.append((ticker, int(period), int(threshold)))
    return branches, scores


def replay_one_branch(args):
    branch_rank, ticker, period, threshold = args
    branch = engine.build_branch(ticker, period, threshold)
    price = engine.opt.trim_to_start_date(engine.opt.load_price_df(ticker))
    if price is None or price.empty:
        return None
    curve, trades = engine.opt.replay_branch(branch, price, "rsi_or_qs")
    if curve is None or curve.empty or trades is None or trades.empty:
        return None
    component = branch.condition
    trade_frame = trades.copy().reset_index(drop=True)
    trade_frame["entry_date"] = pd.to_datetime(trade_frame["entry_date"]).dt.normalize()
    trade_frame["exit_date"] = pd.to_datetime(trade_frame["exit_date"]).dt.normalize()
    trade_frame["branch_rank"] = branch_rank
    trade_frame["component"] = component
    trade_frame["kind"] = engine.classify_branch(component)
    count = len(trade_frame)
    raw_frame = pd.DataFrame(
        {
            "trade_id": [f"{component}__{index}" for index in range(count)],
            "condition": component,
            "entry_date": trade_frame["entry_date"].to_numpy(),
            "exit_date": trade_frame["exit_date"].to_numpy(),
            "branch_rank": branch_rank,
            "kind": engine.classify_branch(component),
            "pnl_pct": trade_frame["pnl_pct"].to_numpy(),
            "pnl_dollar": trade_frame["pnl_dollar"].to_numpy(),
            "exit_reason": trade_frame["exit_reason"].to_numpy(),
        }
    )
    return component, curve.rename(component), trade_frame, raw_frame, count


def load_with_progress_parallel(branches):
    started = time.time()
    frames = []
    curves = {}
    trades_by_component = {}
    total = len(branches)
    signal_rows = 0
    jobs = [
        (branch_rank, ticker, period, threshold)
        for branch_rank, (ticker, period, threshold) in enumerate(branches)
    ]
    print(f"Parallel replay {total} branches | workers={WORKERS}", flush=True)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(replay_one_branch, job) for job in jobs]
        for done, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            if result is not None:
                component, curve, trade_frame, raw_frame, count = result
                curves[component] = curve
                trades_by_component[component] = trade_frame
                frames.append(raw_frame)
                signal_rows += count
            if done % 25 == 0 or done == total:
                elapsed = time.time() - started
                eta = elapsed / done * (total - done)
                print(
                    f"[REPLAY {done}/{total}] signal rows={signal_rows:,}"
                    f" | elapsed={elapsed/60:.1f}m | ETA={eta/60:.1f}m",
                    flush=True,
                )
    if not frames:
        raise RuntimeError("No branch trades were generated")
    raw = pd.concat(frames, ignore_index=True)
    raw = raw.sort_values(["entry_date", "branch_rank", "exit_date", "condition"]).reset_index(drop=True)
    return raw, curves, trades_by_component


def choose_by_cagr_projection(raw: pd.DataFrame, scores: dict[str, float]) -> pd.DataFrame:
    selected = raw.copy()
    selected["_score"] = selected["condition"].map(scores)
    return (
        selected.sort_values(
            ["entry_date", "_score", "branch_rank", "exit_date", "condition"],
            ascending=[True, False, True, True, True],
            kind="stable",
        )
        .drop_duplicates("entry_date", keep="first")
        .drop(columns="_score")
        .reset_index(drop=True)
    )


def summary_row(label: str, selected: pd.DataFrame, portfolio, spy: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> list[object]:
    row = layout.summary_row(label, selected, portfolio, spy, start, end)
    mask = pd.to_datetime(selected["entry_date"]).between(start, end)
    row[3] = "CAGR Pro/S"
    row[4] = int(selected.loc[mask, "overlap_count"].sum())
    # Match the trade-log convention: Profit % = Return $ / 100k.
    row[7] = f"{number(row[9]) / 100_000.0 * 100.0:.1f}%"
    return [clean(value) for value in row[:WIDTH]]


def main() -> int:
    branch_frame = build_branch_list()
    branches, scores = load_branches(branch_frame)
    print(f"Loading and replaying {len(branches)} branches", flush=True)
    raw, curves, trades = load_with_progress_parallel(branches)
    raw["entry_date"] = pd.to_datetime(raw["entry_date"]).dt.normalize()
    raw["exit_date"] = pd.to_datetime(raw["exit_date"]).dt.normalize()
    raw = raw[raw["entry_date"].between(START, END)].copy()
    print(f"OOS signal rows: {len(raw):,}", flush=True)

    selected = choose_by_cagr_projection(raw, scores)
    overlap = raw.groupby("entry_date").size().sub(1)
    selected["overlap_count"] = selected["entry_date"].map(overlap).fillna(0).astype(int)
    used = set(selected["condition"])
    curves = {key: value for key, value in curves.items() if key in used}
    trades = {key: value for key, value in trades.items() if key in used}
    portfolio = engine.build_portfolio("69 ETF CAGR Projection Selection", selected, curves, trades)
    spy = engine.opt.load_spy_benchmark()
    last_date = min(pd.Timestamp(portfolio[0].index[-1]), END)

    rows = []
    title = (
        "Long-Leverage + Non-Leveraged ETFs\n\n"
        "IS CAGR Projection 30%+ | IS TIMAR1 3+ | Minimum 40 IS Trades\n\n"
        "QS/RSI Exit | No MA\n\n"
        f"1 Trade Per Day | {len(selected)} Unique Trades | {len(branches)} Unique Branches\n\n"
        f"Actually Traded Branches: {selected['condition'].nunique()}\n\n"
        f"Overlapping Signals Counted: {int(selected['overlap_count'].sum()):,}\n\n"
        "$100k Fixed Total Capital per selected trade\n"
        "Selection: Highest IS CAGR Projection"
    )
    rows.append([title] + [""] * (WIDTH - 1))
    rows.append([
        "Date",
        "Condition",
        "Daily \nNon-Overlapping\nTrades",
        "Selection",
        "Overlapping \nTrades",
        "Buy Date",
        "Sell Date",
        "Profit %",
        "SPY Profit %",
        "Profit $",
        "TIMAR1",
        "Max DD %",
        "SPY Max DD",
        "Win %",
        "Brian's\nTime In Market %",
        "MB \nTime In Market %",
        "Time In Cash%",
        "Total Trades",
        "AVG Holding Period",
        "Max Holding Period",
        "CAGR %",
        "Brian's\nCAGR % Projection",
        "Trade EFF x CAGR 100%",
        "W% x AVG\nP&L%\n(Trade Eff)",
        "AVG P&L %",
        "Return / Drawdown (CALMAR)",
        "Reward to Risk Ratio",
        "Average Profit Per Trade %",
        "Avg Winning Trade %",
    ])

    for year in range(last_date.year, START.year - 1, -1):
        year_start = pd.Timestamp(year, 1, 1)
        year_end = min(pd.Timestamp(year, 12, 31), last_date)
        rows.append(summary_row(str(year), selected, portfolio, spy, year_start, year_end))
        if year != START.year:
            rows.append([""] * WIDTH)

    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle).writerows(rows)
    print(f"Selected OOS trades: {len(selected)}", flush=True)
    print(f"Actually traded branches: {selected['condition'].nunique()}", flush=True)
    print(f"Overlapping duplicate signals: {int(selected['overlap_count'].sum())}", flush=True)
    print(f"Wrote {OUTPUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
