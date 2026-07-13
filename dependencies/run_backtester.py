from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from common import (
    DATA_DIR,
    RESULTS_DIR,
    Scenario,
    condition_label,
    ensure_dirs,
    load_scenarios,
    load_settings,
    load_tickers,
    read_price_csv,
    unique_in_order,
)
from indicators import calc_rsi_wilder, calc_sma, rolling_min_dollar_volume


RANK_SPECS = [
    ("max_dd_pct", "Best 10 {mode} by Max DD", True),
    ("timar", "Best 10 {mode} by TIMAR %", False),
    ("avg_timar_per_year", "Best 10 {mode} by AVG TIMAR % per Year", False),
    ("avg_timar1_per_year", "Best 10 {mode} by AVG TIMAR1 per Year", False),
    ("avg_return_to_dd_per_year", "Best 10 {mode} by AVG Return to DD per Year", False),
]

FUNNEL_STEPS = [
    ("generated", "Generated Branches"),
    ("volume", "After Daily 3D Dollar Volume Filter"),
    ("tim", "After Time In Market Filter"),
    ("trades", "After Total Trades Filter"),
    ("timar", "After TIMAR Filter"),
]

OUTPUT_COLUMNS = [
    "Ticker",
    "Block",
    "Condition",
    "Period Start",
    "Period End",
    "ETF Sector",
    "CAGR %",
    "Max Drawdown %",
    "Time In Market %",
    "AVG TIMAR % / Year",
    "TIMAR",
    "Median TIMAR per Year",
    "Total Trades",
    "AVG Trades Per Month",
    "Avg Trades Per Day",
    "Median Trades / Day",
    "Median Trades / Month",
    "TIMAR1",
    "Win %",
    "AVG P&L %",
    "Return / Drawdown",
    "Reward to Risk Ratio",
    "Average Profit Per Trade %",
    "Avg Winning Trade %",
]

ETF_SECTOR_MAP = {
    "USO": "Energy",
    "UNG": "Energy",
    "DBO": "Energy",
    "BNO": "Energy",
    "UGA": "Energy",
    "OILK": "Energy",
    "USOY": "Energy",
    "DBE": "Energy",
    "USL": "Energy",
    "UNL": "Energy",
    "GLD": "Precious Metals",
    "IAU": "Precious Metals",
    "SLV": "Precious Metals",
    "GLDM": "Precious Metals",
    "SGOL": "Precious Metals",
    "SIVR": "Precious Metals",
    "SILJ": "Precious Metals",
    "GLTR": "Precious Metals",
    "AAAU": "Precious Metals",
    "OUNZ": "Precious Metals",
    "PPLT": "Precious Metals",
    "BAR": "Precious Metals",
    "PALL": "Precious Metals",
    "IGLD": "Precious Metals",
    "SLVO": "Precious Metals",
    "DBP": "Precious Metals",
    "PLTM": "Precious Metals",
    "GBUG": "Precious Metals",
    "GLDI": "Precious Metals",
    "KGLD": "Precious Metals",
    "BGLD": "Precious Metals",
    "GLDY": "Precious Metals",
    "SLJY": "Precious Metals",
    "GLDW": "Precious Metals",
    "PSLV": "Precious Metals",
    "CPER": "Industrial Metals",
    "DBB": "Industrial Metals",
    "DBA": "Agriculture / Grains",
    "WEAT": "Agriculture / Grains",
    "CORN": "Agriculture / Grains",
    "SOYB": "Agriculture / Grains",
    "KROP": "Agriculture / Grains",
    "TAGS": "Agriculture / Grains",
    "TILL": "Agriculture / Grains",
    "CANE": "Soft Commodities",
    "URA": "Commodity Producer Proxies",
    "GUNR": "Commodity Producer Proxies",
    "GNR": "Commodity Producer Proxies",
    "URNM": "Commodity Producer Proxies",
    "LIT": "Commodity Producer Proxies",
    "NANR": "Commodity Producer Proxies",
    "CCNR": "Commodity Producer Proxies",
    "FTRI": "Commodity Producer Proxies",
    "BATT": "Commodity Producer Proxies",
    "VEGI": "Commodity Producer Proxies",
    "CSNR": "Commodity Producer Proxies",
    "COAL": "Commodity Producer Proxies",
}


@dataclass
class CandidateMetric:
    ticker: str
    scenario_key: str
    scenario_label: str
    exit_style: str
    entry_ma: int | None
    mode: str
    period: int
    threshold: int
    condition: str
    period_start: str
    period_end: str
    cagr: float
    max_dd_pct: float
    tim_pct: float
    timar: float
    avg_timar_per_year: float
    median_timar_per_year: float
    avg_timar1_per_year: float
    avg_return_to_dd_per_year: float
    total_trades: int


def fmt_pct(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}%"


def fmt_ratio(value: float, digits: int = 2) -> str:
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return f"{value:.{digits}f}"


def year_fraction(start: pd.Timestamp, end: pd.Timestamp) -> float:
    return max((end - start).days / 365.25, 1.0 / 365.25)


def compute_yearly_aggregates(
    dates: pd.DatetimeIndex,
    equity_matrix: np.ndarray,
    invested_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    years = pd.Index(dates.year).unique()
    timar_rows = []
    timar1_rows = []
    rtdd_rows = []

    for year in years:
        mask = dates.year == year
        year_dates = dates[mask]
        year_eq = equity_matrix[mask, :]
        year_inv = invested_matrix[mask, :]
        if year_eq.shape[0] == 0:
            continue
        start_vals = year_eq[0, :]
        end_vals = year_eq[-1, :]
        frac = year_fraction(year_dates[0], year_dates[-1])
        cagr = np.full(year_eq.shape[1], -100.0, dtype=float)
        valid = (start_vals > 0.0) & (end_vals > 0.0)
        cagr[valid] = ((end_vals[valid] / start_vals[valid]) ** (1.0 / frac) - 1.0) * 100.0
        peaks = np.maximum.accumulate(year_eq, axis=0)
        dd = np.where(peaks > 0.0, year_eq / peaks - 1.0, 0.0)
        max_dd_pct = np.abs(dd.min(axis=0)) * 100.0
        tim_pct = year_inv.mean(axis=0) * 100.0
        timar = np.zeros_like(cagr)
        mask_tim = tim_pct > 0.0
        timar[mask_tim] = cagr[mask_tim] / (tim_pct[mask_tim] / 100.0)
        timar1 = np.divide(
            timar,
            max_dd_pct,
            out=np.where(timar > 0.0, np.inf, np.where(timar < 0.0, -np.inf, 0.0)),
            where=max_dd_pct > 0.0,
        )
        rtdd = np.divide(
            cagr,
            max_dd_pct,
            out=np.where(cagr > 0.0, np.inf, np.where(cagr < 0.0, -np.inf, 0.0)),
            where=max_dd_pct > 0.0,
        )
        timar_rows.append(timar)
        timar1_rows.append(timar1)
        rtdd_rows.append(rtdd)

    if not timar_rows:
        zeros = np.zeros(equity_matrix.shape[1], dtype=float)
        return zeros, zeros, zeros

    timar_stack = np.vstack(timar_rows)
    timar1_stack = np.vstack(timar1_rows)
    rtdd_stack = np.vstack(rtdd_rows)
    avg_timar = timar_stack.mean(axis=0)
    median_timar = np.median(timar_stack, axis=0)
    avg_timar1 = timar1_stack.mean(axis=0)
    avg_rtdd = rtdd_stack.mean(axis=0)
    return avg_timar, median_timar, avg_timar1, avg_rtdd


def compute_candidate_metrics_for_group(
    ticker: str,
    scenario: Scenario,
    period: int,
    dates: pd.DatetimeIndex,
    close: np.ndarray,
    adj_close: np.ndarray,
    adj_high: np.ndarray,
    volume_pass: np.ndarray,
    rsi: np.ndarray,
    ma_entry: np.ndarray | None,
    thresholds: np.ndarray,
    mode: str,
) -> tuple[list[CandidateMetric], dict[str, int]]:
    n_days = len(dates)
    n_thr = len(thresholds)
    if n_days == 0 or n_thr == 0:
        return [], {step: 0 for step, _ in FUNNEL_STEPS}

    entry_filter = np.ones(n_days, dtype=bool) if ma_entry is None else close > ma_entry
    warmup = max(3, int(np.where(np.isfinite(rsi))[0][0]) + 1 if np.isfinite(rsi).any() else n_days)
    if ma_entry is not None:
        finite_ma = np.where(np.isfinite(ma_entry))[0]
        if finite_ma.size > 0:
            warmup = max(warmup, int(finite_ma[0]) + 1)
        else:
            return [], {step: 0 for step, _ in FUNNEL_STEPS}
    if warmup >= n_days:
        return [], {step: 0 for step, _ in FUNNEL_STEPS}

    active_dates = dates[warmup:]
    active_close = close[warmup:]
    active_adj = adj_close[warmup:]
    active_rsi = rsi[warmup:]
    active_entry_filter = entry_filter[warmup:]
    active_volume_pass = volume_pass[warmup:]
    prev_adj_high = np.roll(adj_high, 1)[warmup:]

    in_trade = np.zeros(n_thr, dtype=bool)
    entry_price = np.zeros(n_thr, dtype=float)
    entry_idx = np.zeros(n_thr, dtype=np.int32)
    realized = np.zeros(n_thr, dtype=float)
    trade_count = np.zeros(n_thr, dtype=np.int32)
    active_bars = np.zeros(n_thr, dtype=np.int32)
    equity_matrix = np.empty((len(active_dates), n_thr), dtype=float)
    invested_matrix = np.empty((len(active_dates), n_thr), dtype=bool)

    for offset in range(len(active_dates)):
        cur_rsi = active_rsi[offset]
        cur_adj = active_adj[offset]
        cur_close = active_close[offset]
        if not np.isfinite(cur_rsi) or not np.isfinite(cur_close):
            unrealized = np.zeros(n_thr, dtype=float)
            live_mask = in_trade & (entry_price > 0.0)
            if live_mask.any():
                unrealized[live_mask] = (cur_adj - entry_price[live_mask]) / entry_price[live_mask] * CAPITAL
            equity_matrix[offset, :] = CAPITAL + realized + unrealized
            invested_matrix[offset, :] = in_trade
            continue

        if mode == "gt":
            rsi_exit = thresholds > cur_rsi
            entry_signal = cur_rsi > thresholds
        else:
            rsi_exit = cur_rsi > thresholds
            entry_signal = cur_rsi < thresholds

        if scenario.exit_style == "rsi_or_qs":
            qs_exit = np.isfinite(prev_adj_high[offset]) and (cur_adj > prev_adj_high[offset])
            exit_now = in_trade & (rsi_exit | qs_exit)
        else:
            exit_now = in_trade & rsi_exit

        if exit_now.any():
            pnl_dollar = (cur_adj - entry_price[exit_now]) / entry_price[exit_now] * CAPITAL
            realized[exit_now] += pnl_dollar
            trade_count[exit_now] += 1
            active_bars[exit_now] += offset - entry_idx[exit_now] + 1
            in_trade[exit_now] = False
            entry_price[exit_now] = 0.0
            entry_idx[exit_now] = 0

        enter_now = (~in_trade) & active_entry_filter[offset] & active_volume_pass[offset] & entry_signal
        if enter_now.any():
            in_trade[enter_now] = True
            entry_price[enter_now] = cur_adj
            entry_idx[enter_now] = offset

        unrealized = np.zeros(n_thr, dtype=float)
        live_mask = in_trade & (entry_price > 0.0)
        if live_mask.any():
            unrealized[live_mask] = (cur_adj - entry_price[live_mask]) / entry_price[live_mask] * CAPITAL
        equity_matrix[offset, :] = CAPITAL + realized + unrealized
        invested_matrix[offset, :] = in_trade

    end_equity = equity_matrix[-1, :]
    full_years = year_fraction(active_dates[0], active_dates[-1])
    cagr = np.full(n_thr, -100.0, dtype=float)
    valid = end_equity > 0.0
    cagr[valid] = ((end_equity[valid] / CAPITAL) ** (1.0 / full_years) - 1.0) * 100.0
    peaks = np.maximum.accumulate(equity_matrix, axis=0)
    dd = np.where(peaks > 0.0, equity_matrix / peaks - 1.0, 0.0)
    max_dd_pct = np.abs(dd.min(axis=0)) * 100.0
    tim_pct = invested_matrix.mean(axis=0) * 100.0
    timar = np.zeros(n_thr, dtype=float)
    mask_tim = tim_pct > 0.0
    timar[mask_tim] = cagr[mask_tim] / (tim_pct[mask_tim] / 100.0)

    avg_timar, median_timar, avg_timar1, avg_rtdd = compute_yearly_aggregates(
        active_dates,
        equity_matrix,
        invested_matrix,
    )

    volume_mask = trade_count > 0
    tim_mask = volume_mask & (tim_pct >= MIN_TIME_IN_MARKET)
    trades_mask = tim_mask & (trade_count >= MIN_TRADES)
    timar_mask = trades_mask & (timar >= MIN_TIMAR)
    funnel_counts = {
        "generated": int(n_thr),
        "volume": int(volume_mask.sum()),
        "tim": int(tim_mask.sum()),
        "trades": int(trades_mask.sum()),
        "timar": int(timar_mask.sum()),
    }

    rows: list[CandidateMetric] = []
    for idx, threshold in enumerate(thresholds.astype(int)):
        if not timar_mask[idx]:
            continue
        rows.append(
            CandidateMetric(
                ticker=ticker,
                scenario_key=scenario.key,
                scenario_label=scenario.label,
                exit_style=scenario.exit_style,
                entry_ma=scenario.entry_ma,
                mode=mode,
                period=int(period),
                threshold=int(threshold),
                condition=condition_label(ticker, int(period), mode, int(threshold)),
                period_start=str(active_dates[0].date()),
                period_end=str(active_dates[-1].date()),
                cagr=round(float(cagr[idx]), 4),
                max_dd_pct=round(float(max_dd_pct[idx]), 4),
                tim_pct=round(float(tim_pct[idx]), 4),
                timar=round(float(timar[idx]), 4),
                avg_timar_per_year=round(float(avg_timar[idx]), 4),
                median_timar_per_year=round(float(median_timar[idx]), 4),
                avg_timar1_per_year=round(float(avg_timar1[idx]), 4),
                avg_return_to_dd_per_year=round(float(avg_rtdd[idx]), 4),
                total_trades=int(trade_count[idx]),
            )
        )
    return rows, funnel_counts


def compute_trade_frequency_metrics(trades_df: pd.DataFrame, start_date: pd.Timestamp, end_date: pd.Timestamp) -> dict:
    if trades_df.empty:
        return {"median_trades_per_day": 0.0, "median_trades_per_month": 0.0}
    entries = pd.to_datetime(trades_df["entry_date"])
    all_days = pd.DatetimeIndex(pd.bdate_range(start_date, end_date))
    per_day = entries.dt.normalize().value_counts().reindex(all_days, fill_value=0)
    all_months = pd.period_range(start=start_date, end=end_date, freq="M")
    per_month = entries.dt.to_period("M").value_counts().reindex(all_months, fill_value=0)
    return {
        "median_trades_per_day": round(float(per_day.median()), 2),
        "median_trades_per_month": round(float(per_month.median()), 2),
    }


def replay_detailed(
    ticker: str,
    scenario: Scenario,
    df: pd.DataFrame,
    period: int,
    threshold: int,
    mode: str,
) -> dict:
    dates = pd.DatetimeIndex(df["Date"])
    close = df["Close"].to_numpy(dtype=float)
    adj_close = df["Adj_Close"].to_numpy(dtype=float)
    high = df["High"].to_numpy(dtype=float)
    volume = df["Volume"].to_numpy(dtype=float)
    adj_factor = np.where(close > 0.0, adj_close / close, 1.0)
    adj_high = high * adj_factor
    volume_pass = rolling_min_dollar_volume(close, volume, 3) >= MIN_VOLUME
    rsi = calc_rsi_wilder(adj_close, period)
    ma_entry = None
    if scenario.entry_ma is not None:
        ma_entry = calc_sma(close, int(scenario.entry_ma))

    entry_filter = np.ones(len(dates), dtype=bool) if ma_entry is None else close > ma_entry
    warmup = max(3, int(np.where(np.isfinite(rsi))[0][0]) + 1 if np.isfinite(rsi).any() else len(dates))
    if ma_entry is not None:
        finite_ma = np.where(np.isfinite(ma_entry))[0]
        if finite_ma.size > 0:
            warmup = max(warmup, int(finite_ma[0]) + 1)
        else:
            raise ValueError("MA window never became valid")
    dates = dates[warmup:]
    close = close[warmup:]
    adj_close = adj_close[warmup:]
    rsi = rsi[warmup:]
    entry_filter = entry_filter[warmup:]
    volume_pass = volume_pass[warmup:]
    prev_adj_high = np.roll(adj_high, 1)[warmup:]

    in_trade = False
    entry_price = 0.0
    entry_date = None
    invested = []
    equity = []
    realized = 0.0
    trades = []

    for i, date in enumerate(dates):
        cur_close = close[i]
        cur_adj = adj_close[i]
        cur_rsi = rsi[i]
        exit_now = False
        if in_trade and np.isfinite(cur_rsi):
            if mode == "gt":
                rsi_exit = threshold > cur_rsi
            else:
                rsi_exit = cur_rsi > threshold
            qs_exit = bool(np.isfinite(prev_adj_high[i]) and cur_adj > prev_adj_high[i]) if scenario.exit_style == "rsi_or_qs" else False
            exit_now = rsi_exit or qs_exit
            if exit_now:
                pnl_pct = (cur_adj - entry_price) / entry_price * 100.0
                pnl_dollar = pnl_pct / 100.0 * CAPITAL
                realized += pnl_dollar
                trades.append(
                    {
                        "entry_date": entry_date,
                        "exit_date": date,
                        "pnl_pct": pnl_pct,
                        "pnl_dollar": pnl_dollar,
                    }
                )
                in_trade = False
                entry_price = 0.0
                entry_date = None

        if (not in_trade) and volume_pass[i] and entry_filter[i] and np.isfinite(cur_rsi):
            if mode == "gt":
                enter_now = cur_rsi > threshold
            else:
                enter_now = cur_rsi < threshold
            if enter_now:
                in_trade = True
                entry_price = cur_adj
                entry_date = date

        unrealized = ((cur_adj - entry_price) / entry_price * CAPITAL) if in_trade and entry_price > 0.0 else 0.0
        equity.append(CAPITAL + realized + unrealized)
        invested.append(in_trade)

    equity_s = pd.Series(equity, index=dates, dtype=float)
    invested_s = pd.Series(invested, index=dates, dtype=bool)
    trades_df = pd.DataFrame(trades)
    years = year_fraction(dates[0], dates[-1])
    end_equity = float(equity_s.iloc[-1])
    cagr = ((end_equity / CAPITAL) ** (1.0 / years) - 1.0) * 100.0 if end_equity > 0.0 else -100.0
    dd = equity_s / equity_s.cummax() - 1.0
    max_dd_pct = abs(float(dd.min())) * 100.0 if len(dd) else 0.0
    tim_pct = float(invested_s.mean()) * 100.0 if len(invested_s) else 0.0
    timar = cagr / (tim_pct / 100.0) if tim_pct > 0.0 else 0.0
    timar1 = timar / max_dd_pct if max_dd_pct > 0.0 else (math.inf if timar > 0 else 0.0)
    rtdd = cagr / max_dd_pct if max_dd_pct > 0.0 else (math.inf if cagr > 0 else 0.0)

    avg_timar, median_timar, avg_timar1, avg_rtdd = compute_yearly_aggregates(
        pd.DatetimeIndex(dates),
        equity_s.to_numpy(dtype=float).reshape(-1, 1),
        invested_s.to_numpy(dtype=bool).reshape(-1, 1),
    )

    total_trades = len(trades_df)
    avg_trades_per_month = total_trades / (years * 12.0) if years > 0.0 else 0.0
    avg_trades_per_day = total_trades / max(len(dates), 1)
    freq = compute_trade_frequency_metrics(trades_df, dates[0], dates[-1])

    if trades_df.empty:
        win_pct = avg_pnl_pct = avg_profit_per_trade_pct = avg_winning_trade_pct = reward_to_risk = 0.0
    else:
        wins = trades_df[trades_df["pnl_pct"] > 0.0]
        losses = trades_df[trades_df["pnl_pct"] <= 0.0]
        win_pct = float((trades_df["pnl_pct"] > 0.0).mean()) * 100.0
        avg_pnl_pct = float(trades_df["pnl_pct"].mean())
        avg_profit_per_trade_pct = avg_pnl_pct
        avg_winning_trade_pct = float(wins["pnl_pct"].mean()) if not wins.empty else 0.0
        avg_win_dollar = float(wins["pnl_dollar"].mean()) if not wins.empty else 0.0
        avg_loss_dollar = abs(float(losses["pnl_dollar"].mean())) if not losses.empty else 0.0
        reward_to_risk = avg_win_dollar / avg_loss_dollar if avg_loss_dollar > 0.0 else 0.0

    return {
        "Period Start": str(dates[0].date()),
        "Period End": str(dates[-1].date()),
        "CAGR %": fmt_pct(cagr, 1),
        "Max Drawdown %": fmt_pct(max_dd_pct, 1),
        "Time In Market %": fmt_pct(tim_pct, 1),
        "AVG TIMAR % / Year": fmt_pct(float(avg_timar[0]), 1),
        "TIMAR": fmt_pct(timar, 1),
        "Median TIMAR per Year": fmt_pct(float(median_timar[0]), 1),
        "Total Trades": total_trades,
        "AVG Trades Per Month": round(avg_trades_per_month, 2),
        "Avg Trades Per Day": round(avg_trades_per_day, 3),
        "Median Trades / Day": freq["median_trades_per_day"],
        "Median Trades / Month": freq["median_trades_per_month"],
        "TIMAR1": fmt_ratio(timar1, 2),
        "Win %": fmt_pct(win_pct, 1),
        "AVG P&L %": fmt_pct(avg_pnl_pct, 2),
        "Return / Drawdown": fmt_ratio(rtdd, 2),
        "Reward to Risk Ratio": fmt_ratio(reward_to_risk, 2),
        "Average Profit Per Trade %": fmt_pct(avg_profit_per_trade_pct, 2),
        "Avg Winning Trade %": fmt_pct(avg_winning_trade_pct, 2),
        "_avg_timar1_per_year": float(avg_timar1[0]),
        "_avg_return_to_dd_per_year": float(avg_rtdd[0]),
    }


def select_top_candidates(candidates: pd.DataFrame, top_n: int) -> pd.DataFrame:
    selected_frames = []
    for (ticker, scenario_key, mode), grp in candidates.groupby(["ticker", "scenario_key", "mode"], sort=False):
        for metric_key, _, ascending in RANK_SPECS:
            sort_cols = [metric_key, "timar", "cagr", "total_trades", "condition"]
            sort_asc = [ascending, False, False, False, True]
            top = grp.sort_values(sort_cols, ascending=sort_asc, kind="stable").head(top_n).copy()
            top["rank_metric"] = metric_key
            selected_frames.append(top)
    if not selected_frames:
        return pd.DataFrame()
    selected = pd.concat(selected_frames, ignore_index=True)
    selected = selected.drop_duplicates(
        subset=["ticker", "scenario_key", "mode", "period", "threshold", "rank_metric"],
        keep="first",
    )
    return selected


def build_layout_rows(summary_df: pd.DataFrame, detailed_lookup: dict[tuple, dict]) -> list[dict]:
    rows: list[dict] = []
    blank = {col: "" for col in OUTPUT_COLUMNS}

    for ticker in unique_in_order(summary_df["ticker"].tolist()):
        ticker_df = summary_df[summary_df["ticker"] == ticker].copy()
        unique_conditions = ticker_df[["condition", "mode"]].drop_duplicates()
        lt_count = int((unique_conditions["mode"] == "lt").sum())
        gt_count = int((unique_conditions["mode"] == "gt").sum())
        summary_row = blank.copy()
        summary_row["Ticker"] = ticker
        summary_row["Block"] = f"Total Branches: {len(unique_conditions)} | GT Conditions Count: {gt_count} | LT Conditions Count: {lt_count}"
        summary_row["ETF Sector"] = ETF_SECTOR_MAP.get(ticker, "")
        rows.append(summary_row)

        for scenario in SCENARIOS:
            scenario_df = ticker_df[ticker_df["scenario_key"] == scenario.key].copy()
            scenario_row = blank.copy()
            scenario_row["Block"] = scenario.label
            scenario_row["ETF Sector"] = ETF_SECTOR_MAP.get(ticker, "")

            if scenario_df.empty:
                scenario_row["Condition"] = "None survived the filters"
                rows.append(scenario_row)
                rows.append(blank.copy())
                continue

            rows.append(scenario_row)

            for mode in ("lt", "gt"):
                mode_df = scenario_df[scenario_df["mode"] == mode].copy()
                for metric_key, block_label, ascending in RANK_SPECS:
                    block_row = blank.copy()
                    block_row["Block"] = block_label.format(mode=mode.upper())
                    block_row["ETF Sector"] = ETF_SECTOR_MAP.get(ticker, "")

                    block_df = mode_df[mode_df["rank_metric"] == metric_key].copy()
                    if block_df.empty:
                        block_row["Condition"] = "None survived the filters"
                        rows.append(block_row)
                        continue

                    rows.append(block_row)

                    sort_cols = [metric_key, "timar", "cagr", "total_trades", "condition"]
                    sort_asc = [ascending, False, False, False, True]
                    block_df = block_df.sort_values(sort_cols, ascending=sort_asc, kind="stable").reset_index(drop=True)
                    for rec in block_df.itertuples(index=False):
                        key = (rec.ticker, rec.scenario_key, rec.mode, int(rec.period), int(rec.threshold))
                        metrics = detailed_lookup[key]
                        out = blank.copy()
                        out["Block"] = ""
                        out["Condition"] = rec.condition
                        out["ETF Sector"] = ETF_SECTOR_MAP.get(ticker, "")
                        for col in OUTPUT_COLUMNS[3:]:
                            out[col] = metrics.get(col, "")
                        out["ETF Sector"] = ETF_SECTOR_MAP.get(ticker, "")
                        rows.append(out)

            rows.append(blank.copy())
    return rows


def load_is_data_for_ticker(ticker: str, is_end: pd.Timestamp) -> pd.DataFrame | None:
    path = DATA_DIR / f"{ticker}.csv"
    if not path.exists():
        return None
    df = read_price_csv(path)
    if df.empty:
        return None
    if df["Date"].iloc[0] >= STARTED_BEFORE:
        return None
    df = df[df["Date"] <= is_end].copy().reset_index(drop=True)
    if len(df) < 40:
        return None
    return df


def run_for_ticker(ticker: str) -> tuple[list[CandidateMetric], list[dict]]:
    df = load_is_data_for_ticker(ticker, IS_END)
    if df is None:
        return [], []

    dates = pd.DatetimeIndex(df["Date"])
    close = df["Close"].to_numpy(dtype=float)
    adj_close = df["Adj_Close"].to_numpy(dtype=float)
    high = df["High"].to_numpy(dtype=float)
    volume = df["Volume"].to_numpy(dtype=float)
    adj_factor = np.where(close > 0.0, adj_close / close, 1.0)
    adj_high = high * adj_factor
    volume_pass = rolling_min_dollar_volume(close, volume, 3) >= MIN_VOLUME

    ma_cache = {window: calc_sma(close, int(window)) for window in {s.entry_ma for s in SCENARIOS if s.entry_ma is not None}}
    rsi_cache = {period: calc_rsi_wilder(adj_close, period) for period in range(PERIOD_MIN, PERIOD_MAX + 1)}
    all_rows: list[CandidateMetric] = []
    funnel_records: list[dict] = []

    for scenario in SCENARIOS:
        ma_entry = ma_cache.get(scenario.entry_ma) if scenario.entry_ma is not None else None
        for period in range(PERIOD_MIN, PERIOD_MAX + 1):
            rsi = rsi_cache[period]
            thresholds = np.arange(THRESHOLD_MIN, THRESHOLD_MAX + 1, dtype=float)
            for mode in ("lt", "gt"):
                rows, funnel_counts = compute_candidate_metrics_for_group(
                    ticker=ticker,
                    scenario=scenario,
                    period=period,
                    dates=dates,
                    close=close,
                    adj_close=adj_close,
                    adj_high=adj_high,
                    volume_pass=volume_pass,
                    rsi=rsi,
                    ma_entry=ma_entry,
                    thresholds=thresholds,
                    mode=mode,
                )
                all_rows.extend(rows)
                for step_key, _ in FUNNEL_STEPS:
                    funnel_records.append(
                        {
                            "ticker": ticker,
                            "scenario_key": scenario.key,
                            "scenario_label": scenario.label,
                            "step_key": step_key,
                            "mode": mode,
                            "count": int(funnel_counts[step_key]),
                        }
                    )
    return all_rows, funnel_records


def main() -> None:
    ensure_dirs()
    print(f"Running branch matrix backtester from {DATA_DIR}")
    all_candidates: list[CandidateMetric] = []
    all_funnel_records: list[dict] = []
    tickers = load_tickers()
    started = time.time()
    for idx, ticker in enumerate(tickers, start=1):
        rows, funnel_records = run_for_ticker(ticker)
        all_candidates.extend(rows)
        all_funnel_records.extend(funnel_records)
        elapsed = time.time() - started
        avg = elapsed / idx if idx else 0.0
        remaining = avg * (len(tickers) - idx)
        print(
            f"[{idx}/{len(tickers)}] {ticker}: {len(rows):,} candidate rows | "
            f"elapsed {elapsed/60.0:.1f}m | ETA {remaining/60.0:.1f}m"
        )

    if not all_candidates:
        raise SystemExit("No surviving candidate branches were produced.")

    candidates_df = pd.DataFrame([asdict(row) for row in all_candidates])
    candidates_df.to_csv(RESULTS_DIR / "all_candidate_metrics.csv", index=False, encoding="utf-8-sig")

    if all_funnel_records:
        funnel_df = pd.DataFrame(all_funnel_records)
        funnel_df.to_csv(RESULTS_DIR / "filter_funnel_detailed.csv", index=False, encoding="utf-8-sig")

        step_order = {key: idx for idx, (key, _) in enumerate(FUNNEL_STEPS, start=1)}
        step_label = {key: label for key, label in FUNNEL_STEPS}
        by_ticker = (
            funnel_df.groupby(["scenario_key", "scenario_label", "step_key", "ticker"], as_index=False)["count"]
            .sum()
        )
        summary = (
            funnel_df.groupby(["scenario_key", "scenario_label", "step_key", "mode"], as_index=False)["count"]
            .sum()
            .pivot_table(
                index=["scenario_key", "scenario_label", "step_key"],
                columns="mode",
                values="count",
                aggfunc="sum",
                fill_value=0,
            )
            .reset_index()
        )
        if "lt" not in summary.columns:
            summary["lt"] = 0
        if "gt" not in summary.columns:
            summary["gt"] = 0
        etf_counts = (
            by_ticker[by_ticker["count"] > 0]
            .groupby(["scenario_key", "scenario_label", "step_key"])["ticker"]
            .nunique()
            .reset_index(name="etf_count")
        )
        summary = summary.merge(etf_counts, on=["scenario_key", "scenario_label", "step_key"], how="left")
        summary["etf_count"] = summary["etf_count"].fillna(0).astype(int)
        summary["total_branches"] = summary["lt"].astype(int) + summary["gt"].astype(int)
        summary["step_label"] = summary["step_key"].map(step_label)
        summary["step_order"] = summary["step_key"].map(step_order)
        summary = summary.rename(columns={"lt": "lt_count", "gt": "gt_count"})
        summary = summary[
            ["scenario_key", "scenario_label", "step_order", "step_key", "step_label", "etf_count", "total_branches", "lt_count", "gt_count"]
        ].sort_values(["scenario_label", "step_order"]).reset_index(drop=True)
        summary.to_csv(RESULTS_DIR / "filter_funnel_summary.csv", index=False, encoding="utf-8-sig")

    selected_df = select_top_candidates(candidates_df, TOP_N)

    detailed_lookup: dict[tuple, dict] = {}
    for ticker in unique_in_order(selected_df["ticker"].tolist()):
        df = load_is_data_for_ticker(ticker, IS_END)
        if df is None:
            continue
        ticker_selected = selected_df[selected_df["ticker"] == ticker]
        unique_keys = ticker_selected[["ticker", "scenario_key", "mode", "period", "threshold"]].drop_duplicates()
        scenario_by_key = {scenario.key: scenario for scenario in SCENARIOS}
        for rec in unique_keys.itertuples(index=False):
            scenario = scenario_by_key[str(rec.scenario_key)]
            metrics = replay_detailed(ticker, scenario, df, int(rec.period), int(rec.threshold), str(rec.mode))
            detailed_lookup[(ticker, str(rec.scenario_key), str(rec.mode), int(rec.period), int(rec.threshold))] = metrics

    layout_rows = build_layout_rows(selected_df, detailed_lookup)
    out_df = pd.DataFrame(layout_rows, columns=OUTPUT_COLUMNS)
    out_path = RESULTS_DIR / "branch_matrix.csv"
    out_df.to_csv(out_path, index=False, encoding="utf-8-sig")

    print("\nMatrix backtest complete")
    print(f"Total elapsed   : {(time.time() - started)/60.0:.1f}m")
    print(f"Candidate metrics: {RESULTS_DIR / 'all_candidate_metrics.csv'}")
    print(f"Main output      : {out_path}")


SETTINGS = load_settings()
SCENARIOS = load_scenarios(SETTINGS)
IS_END = pd.Timestamp(os.environ.get("RUN_IS_END", SETTINGS["is_end"]))
STARTED_BEFORE = pd.Timestamp(os.environ.get("RUN_STARTED_BEFORE", SETTINGS["started_before"]))
PERIOD_MIN = int(SETTINGS["period_min"])
PERIOD_MAX = int(SETTINGS["period_max"])
THRESHOLD_MIN = int(SETTINGS["threshold_min"])
THRESHOLD_MAX = int(SETTINGS["threshold_max"])
TOP_N = int(SETTINGS["top_n"])
MIN_TRADES = int(os.environ.get("RUN_MIN_TRADES", SETTINGS["min_trades"]))
MIN_TIMAR = float(os.environ.get("RUN_MIN_TIMAR", SETTINGS["min_timar"]))
MIN_TIME_IN_MARKET = float(os.environ.get("RUN_MIN_TIME_IN_MARKET", SETTINGS["min_time_in_market_pct"]))
MIN_VOLUME = float(os.environ.get("RUN_MIN_VOLUME", SETTINGS["min_daily_3d_dollar_volume"]))
CAPITAL = float(SETTINGS["capital"])


if __name__ == "__main__":
    sys.exit(main())
