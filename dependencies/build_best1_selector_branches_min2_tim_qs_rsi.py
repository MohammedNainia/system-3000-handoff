from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
MB_SCRIPTS = ROOT.parent / "Automation Code" / "MB Systems" / "matrix_bt" / "scripts"
if str(MB_SCRIPTS) not in sys.path:
    sys.path.append(str(MB_SCRIPTS))

import run_backtester as rb  # type: ignore
from build_optimized_vs_non_optimized_branches import common_single_ticker_start, load_price_df as branch_load_price_df, replay_single_branch, summarize_slice, trim_to_start_date  # type: ignore
from run_selected_branch_portfolio import load_price_df  # type: ignore
from run_selected_branch_portfolio import SelectedBranch  # type: ignore
from run_single_ticker_lt_best import build_ticker_cache, summarize_ma_batch  # type: ignore


OUTPUT = Path(
    os.environ.get(
        "BEST3_SELECTOR_BRANCHES_MIN2_TIM_OUTPUT",
        str(
            ROOT
            / (
                f"best3_selector_branches_"
                f"min{str(os.environ.get('BEST_SELECTOR_MIN_TIM', '2')).replace('.', '_')}"
                f"{('_max' + str(os.environ.get('BEST_SELECTOR_MAX_TIM')).replace('.', '_')) if os.environ.get('BEST_SELECTOR_MAX_TIM') else ''}"
                f"_tim_qs_rsi.csv"
            )
        ),
    )
)
TICKERS = [ticker.strip().upper() for ticker in os.environ.get("BEST_SELECTOR_TICKERS", "QQQ,SPY,DIA,XLK").split(",") if ticker.strip()]
SELECTORS = [
    selector.strip()
    for selector in os.environ.get(
        "BEST_SELECTOR_SELECTORS",
        "Trade Efficiency,CAGR Projection,TIMAR1,Profit %,Win %",
    ).split(",")
    if selector.strip()
]
EXIT_LABEL = "QS / RSI"
MIN_TIM = float(os.environ.get("BEST_SELECTOR_MIN_TIM", "2.0"))
MAX_TIM = float(os.environ["BEST_SELECTOR_MAX_TIM"]) if os.environ.get("BEST_SELECTOR_MAX_TIM") else None
MAX_DD_FILTER = float(os.environ.get("BEST_SELECTOR_MAX_DD", "20.0"))
MIN_TRADES = int(os.environ.get("BEST_SELECTOR_MIN_TRADES", "1"))
TOP_N = int(os.environ.get("BEST_SELECTOR_TOP_N", "3"))
IS_END_DATE = pd.Timestamp(os.environ.get("BEST_SELECTOR_IS_END", "2022-12-31"))
OOS_START_DATE = pd.Timestamp(os.environ.get("BEST_SELECTOR_OOS_START", "2023-01-01"))
OUTPUT_COLUMNS = [
    "Condition",
    "Selector",
    "Rank",
    "Sample",
    "Period Start",
    "Period End",
    "OOS Last 20D Avg Volume",
    "Exit",
    "TIMAR1",
    "Max DD %",
    "SPY Max DD",
    "Time In Market %",
    "Time In Cash%",
    "Total Trades",
    "AVG Holding Period",
    "Max Holding Period",
    "CAGR %",
    "CAGR % Projection",
    "Return $",
    "SPY Profit %",
    "Trade EFF x CAGR 100%",
    "W% x PL%\n(Trade Eff)",
    "Win %",
    "AVG P&L %",
    "Return / Drawdown (CALMAR)",
    "Reward to Risk Ratio",
    "Average Profit Per Trade %",
    "Avg Winning Trade %",
    "Profit %",
]


def pct_to_float(value: object) -> float:
    text = str(value or "").replace("%", "").replace(",", "").strip()
    if not text:
        return 0.0
    return float(text)


def fmt_pct(value: float, decimals: int = 1) -> str:
    return f"{value:.{decimals}f}%"


def humanize_volume(value: float) -> str:
    abs_value = abs(float(value))
    if abs_value >= 1_000_000_000:
        return f"{value / 1_000_000_000:.1f}B"
    if abs_value >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    if abs_value >= 1_000:
        return f"{value / 1_000:.1f}K"
    return f"{value:.0f}"


def compute_oos_last20_avg_volume(ticker: str, start_date: pd.Timestamp) -> str:
    df = trim_to_start_date(branch_load_price_df(ticker), start_date)
    if df is None or df.empty:
        return ""
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    oos_df = df[df["Date"] >= OOS_START_DATE].copy()
    if oos_df.empty or "Volume" not in oos_df.columns:
        return ""
    avg_volume = float(pd.to_numeric(oos_df.tail(20)["Volume"], errors="coerce").dropna().mean())
    return humanize_volume(avg_volume) if pd.notna(avg_volume) else ""


def single_branch_summary_custom_split(
    ticker: str,
    period: int,
    threshold: int,
    start_date: pd.Timestamp,
    spy_adj: pd.Series,
) -> dict[str, dict[str, object]]:
    df = trim_to_start_date(branch_load_price_df(ticker), start_date)
    if df is None or df.empty:
        raise RuntimeError(f"Missing price data for {ticker}")
    branch = SelectedBranch(
        ticker=ticker,
        condition=f"{period}d RSI {ticker} LT{threshold}",
        mode="lt",
        period=period,
        threshold=threshold,
        best_exit="rsi_or_qs",
        best_ma=None,
        best_ma_kind=None,
        best_ma_specs=None,
        best_ma_label="None",
    )
    curve, trades_df = replay_single_branch(branch, df)
    equity = rb.CAPITAL + curve
    invested = pd.Series(0.0, index=curve.index, name="InvestedPct")
    if trades_df is not None and not trades_df.empty:
        for _, trade in trades_df.iterrows():
            mask = (invested.index >= pd.to_datetime(trade["entry_date"])) & (invested.index <= pd.to_datetime(trade["exit_date"]))
            invested.loc[mask] = 100.0
    return {
        "is": summarize_slice(equity, invested, trades_df, spy_adj, pd.Timestamp(curve.index[0]), IS_END_DATE),
        "oos": summarize_slice(equity, invested, trades_df, spy_adj, OOS_START_DATE, pd.Timestamp(curve.index[-1])),
    }


def build_candidate_rows(ticker: str, start_date: pd.Timestamp) -> list[dict[str, object]]:
    full_df = trim_to_start_date(load_price_df(ticker), start_date)
    if full_df is None or full_df.empty:
        return []
    is_df = full_df[full_df["Date"] <= IS_END_DATE].copy().reset_index(drop=True)
    is_df = trim_to_start_date(is_df, start_date)
    if is_df is None or is_df.empty:
        return []

    original_min_tim = rb.MIN_TIME_IN_MARKET
    rb.MIN_TIME_IN_MARKET = MIN_TIM
    try:
        cache = build_ticker_cache(is_df)
        rows: list[dict[str, object]] = []
        for period in range(rb.PERIOD_MIN, rb.PERIOD_MAX + 1):
            rows.extend(summarize_ma_batch(ticker, cache, period, "lt", None, "None", MIN_TRADES))
    finally:
        rb.MIN_TIME_IN_MARKET = original_min_tim

    filtered: list[dict[str, object]] = []
    full_years = rb.year_fraction(
        pd.Timestamp(is_df["Date"].iloc[0]), pd.Timestamp(is_df["Date"].iloc[-1])
    )
    for row in rows:
        if str(row.get("best_exit")) != EXIT_LABEL:
            continue
        tim = float(row.get("_time_in_market_num", 0.0))
        cagr = float(row.get("_cagr_num", 0.0))
        max_dd = float(row.get("_max_dd_pct_num", 0.0))
        row["Trade Efficiency"] = float(row.get("_trade_eff_num", 0.0))
        row["CAGR Projection"] = (cagr / (tim / 100.0)) if tim > 0.0 else 0.0
        row["TIMAR1"] = (row["CAGR Projection"] / max_dd) if max_dd > 0.0 else (float("inf") if row["CAGR Projection"] > 0.0 else 0.0)
        row["ProfitPctNum"] = (
            ((1.0 + cagr / 100.0) ** full_years - 1.0) * 100.0
            if cagr > -100.0
            else -100.0
        )
        row["WinPctNum"] = float(row.get("_win_pct_num", 0.0))
        filtered.append(row)
    return filtered


def select_best_rows(candidates: list[dict[str, object]], selector: str) -> list[dict[str, object]]:
    rows = [
        row for row in candidates
        if float(row.get("_time_in_market_num", 0.0)) >= MIN_TIM
        and (MAX_TIM is None or float(row.get("_time_in_market_num", 0.0)) < MAX_TIM)
        and float(row.get("_max_dd_pct_num", 0.0)) <= MAX_DD_FILTER
    ]
    if not rows:
        return []
    df = pd.DataFrame(rows)
    if selector == "Profit %":
        score_col = "ProfitPctNum"
    elif selector == "Win %":
        score_col = "WinPctNum"
    elif selector == "CAGR":
        score_col = "_cagr_num"
    elif selector == "Max DD":
        score_col = "_max_dd_pct_num"
    else:
        score_col = selector
    ascending = selector == "Max DD"
    ranked = (
        df.sort_values(
            [score_col, "Trade Efficiency", "CAGR Projection", "condition"],
            ascending=[ascending, False, False, True],
            kind="stable",
        )
        .head(TOP_N)
    )
    return [row.to_dict() for _, row in ranked.iterrows()]


def main() -> int:
    start_date = common_single_ticker_start()
    output_rows: list[dict[str, object]] = []
    spy_df = trim_to_start_date(load_price_df("SPY"), start_date)
    if spy_df is None or spy_df.empty:
        raise RuntimeError("Missing SPY benchmark data")
    spy_adj = spy_df.set_index("Date")["Adj_Close"].astype(float).sort_index()

    for ticker in TICKERS:
        print(f"[{ticker}] loading candidates", flush=True)
        candidates = build_candidate_rows(ticker, start_date)
        oos_last20_avg_volume = compute_oos_last20_avg_volume(ticker, start_date)
        for selector in SELECTORS:
            best_rows = select_best_rows(candidates, selector)
            if not best_rows:
                print(f"[{ticker}] {selector} | no branch survived", flush=True)
                output_rows.append(
                    {
                        "Condition": "",
                        "Selector": selector,
                        "Rank": "",
                        "Sample": "",
                        "Period Start": "",
                        "Period End": "",
                        "OOS Last 20D Avg Volume": oos_last20_avg_volume,
                        "Exit": "",
                        "TIMAR1": "",
                        "Max DD %": "",
                        "SPY Max DD": "",
                        "Time In Market %": "",
                        "Time In Cash%": "",
                        "Total Trades": "",
                        "AVG Holding Period": "",
                        "Max Holding Period": "",
                        "CAGR %": "",
                        "CAGR % Projection": "",
                        "Return $": "",
                        "SPY Profit %": "",
                        "Trade EFF x CAGR 100%": "",
                        "W% x PL%\n(Trade Eff)": "",
                        "Win %": "",
                        "AVG P&L %": "",
                        "Return / Drawdown (CALMAR)": "",
                        "Reward to Risk Ratio": "",
                        "Average Profit Per Trade %": "",
                        "Avg Winning Trade %": "",
                        "Profit %": "",
                    }
                )
                continue
            for rank, best in enumerate(best_rows, start=1):
                summaries = single_branch_summary_custom_split(
                    ticker,
                    int(best["period"]),
                    int(best["threshold"]),
                    start_date,
                    spy_adj,
                )
                print(
                    f"[{ticker}] {selector} | #{rank} | {best['condition']} | IS trades {best.get('_total_trades_num', '')}",
                    flush=True,
                )
                for sample in ["IS", "OOS"]:
                    metrics = summaries.get(sample.lower(), {})
                    win_pct = pct_to_float(metrics.get("Win %", ""))
                    avg_pnl = pct_to_float(metrics.get("AVG P&L %", ""))
                    cagr_projection = pct_to_float(metrics.get("CAGR % Projection", ""))
                    trade_eff = (win_pct / 100.0) * avg_pnl
                    trade_eff_x_cagr = trade_eff * cagr_projection
                    output_rows.append(
                        {
                            "Condition": str(best["condition"]),
                            "Selector": selector,
                            "Rank": rank,
                            "Sample": sample,
                            "Period Start": metrics.get("Period Start", ""),
                            "Period End": metrics.get("Period End", ""),
                            "OOS Last 20D Avg Volume": oos_last20_avg_volume,
                            "Exit": EXIT_LABEL,
                            "TIMAR1": metrics.get("TIMAR1", ""),
                            "Max DD %": metrics.get("Max Drawdown %", ""),
                            "SPY Max DD": metrics.get("SPY Max DD", ""),
                            "Time In Market %": metrics.get("Time In Market %", ""),
                            "Time In Cash%": metrics.get("Time In Cash%", ""),
                            "Total Trades": metrics.get("Total Trades", ""),
                            "AVG Holding Period": metrics.get("AVG Holding Period", ""),
                            "Max Holding Period": metrics.get("Max Holding Period", ""),
                            "CAGR %": metrics.get("CAGR %", ""),
                            "CAGR % Projection": metrics.get("CAGR % Projection", ""),
                            "Return $": metrics.get("Return $", ""),
                            "SPY Profit %": metrics.get("SPY Profit %", ""),
                            "Trade EFF x CAGR 100%": fmt_pct(trade_eff_x_cagr, 2),
                            "W% x PL%\n(Trade Eff)": fmt_pct(trade_eff, 2),
                            "Win %": metrics.get("Win %", ""),
                            "AVG P&L %": metrics.get("AVG P&L %", ""),
                            "Return / Drawdown (CALMAR)": metrics.get("Return / Drawdown (CALMAR)", ""),
                            "Reward to Risk Ratio": metrics.get("Reward to Risk Ratio", ""),
                            "Average Profit Per Trade %": metrics.get("Average Profit Per Trade %", ""),
                            "Avg Winning Trade %": metrics.get("Avg Winning Trade %", ""),
                            "Profit %": metrics.get("Profit %", ""),
                        }
                    )

    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(output_rows)

    print(f"Wrote {len(output_rows)} rows to {OUTPUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
