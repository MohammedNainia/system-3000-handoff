from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
import sys
import time

import pandas as pd


ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import build_best1_selector_branches_min2_tim_qs_rsi as base


NONLEV_SOURCE = ROOT / "nonleveraged_noninverse_etfs_pre2015_is40_isvol3m.csv"
OUTPUT = ROOT / "69etf_direct_min30_is_profit_min3_is_timar_branch_list.csv"
LONG_LEVERAGED = ["TQQQ", "UPRO", "UDOW", "TECL", "SSO", "SOXL", "QLD", "TMF", "TNA", "UCO", "AGQ"]
IS_END = pd.Timestamp("2019-12-31")
OOS_START = pd.Timestamp("2020-01-01")
WORKERS = max(1, min(8, (os.cpu_count() or 4) - 1))


def nonlev_tickers():
    data = pd.read_csv(NONLEV_SOURCE, header=1, dtype=str, keep_default_na=False)
    tickers = data["Ticker"].str.upper().drop_duplicates().tolist()
    if len(tickers) != 58:
        raise RuntimeError(f"Expected 58 non-leveraged ETFs, found {len(tickers)}")
    return tickers


def process_ticker(ticker):
    base.IS_END_DATE = IS_END
    base.OOS_START_DATE = OOS_START
    base.MIN_TRADES = 40
    base.MIN_TIM = 0.0
    base.MAX_TIM = None
    base.MAX_DD_FILTER = 1_000_000.0
    candidates = base.build_candidate_rows(ticker, base.common_single_ticker_start())
    passing = []
    for row in candidates:
        if float(row["ProfitPctNum"]) < 30.0 or float(row["TIMAR1"]) < 3.0:
            continue
        passing.append({
            "Condition": row["condition"],
            "Ticker": ticker,
            "Period": int(row["period"]),
            "Threshold": int(row["threshold"]),
            "Exit": "QS / RSI",
            "IS Profit %": f"{float(row['ProfitPctNum']):.1f}%",
            "IS CAGR Projection": f"{float(row['CAGR Projection']):.1f}%",
            "IS TIMAR1": round(float(row["TIMAR1"]), 2),
            "IS Win %": f"{float(row['WinPctNum']):.1f}%",
            "IS Max DD %": f"{float(row['_max_dd_pct_num']):.1f}%",
            "IS Total Trades": int(row["_total_trades_num"]),
        })
    return ticker, len(candidates), passing


def number(value):
    return float(str(value).replace("%", "").replace(",", ""))


def main():
    tickers = list(dict.fromkeys(LONG_LEVERAGED + nonlev_tickers()))
    if len(tickers) != 69:
        raise RuntimeError(f"Expected 69 unique ETFs, found {len(tickers)}")
    started = time.time()
    completed = {}
    print(f"Starting {len(tickers)} ETFs | workers={WORKERS}", flush=True)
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
    frame["_profit"] = frame["IS Profit %"].map(number)
    frame = frame.sort_values(["_profit", "Condition"], ascending=[False, True]).drop(columns="_profit")
    frame.insert(0, "IS Profit Rank", range(1, len(frame) + 1))
    frame.to_csv(OUTPUT, index=False, encoding="utf-8-sig")
    print(f"Passing unique branches: {len(frame)}", flush=True)
    print(f"ETFs with passing branches: {frame['Ticker'].nunique()}", flush=True)
    print(f"Wrote {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
