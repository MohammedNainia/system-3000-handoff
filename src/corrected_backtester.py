from __future__ import annotations

import json
import math
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


CONDITION_RE = re.compile(r"^(\d+)d RSI ([A-Z]+) LT(\d+)$")


@dataclass(frozen=True)
class Branch:
    ticker: str
    period: int
    threshold: int

    @property
    def condition(self) -> str:
        return f"{self.period}d RSI {self.ticker} LT{self.threshold}"


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    root = path.resolve().parents[1]
    config["_repo_root"] = str(root)
    config["_data_dir"] = str((root / config["data_dir"]).resolve())
    config["_output_dir"] = str((root / config["output_dir"]).resolve())
    Path(config["_output_dir"]).mkdir(parents=True, exist_ok=True)
    return config


def unique(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        ticker = str(value).strip().upper()
        if ticker and ticker not in seen:
            seen.add(ticker)
            out.append(ticker)
    return out


def read_group_tickers(config: dict, group: str) -> list[str]:
    repo_root = Path(config["_repo_root"])
    txt_path = repo_root / "tickers" / f"{group}.txt"
    if txt_path.exists():
        return unique(
            raw.strip().upper()
            for raw in txt_path.read_text(encoding="utf-8").splitlines()
            if raw.strip() and not raw.strip().startswith("#")
        )
    return unique(config["groups"].get(group, []))


def tickers_for_groups(config: dict, groups: list[str]) -> list[str]:
    values: list[str] = []
    for group in groups:
        if group not in config["groups"]:
            raise ValueError(f"Unknown group: {group}")
        values.extend(read_group_tickers(config, group))
    return unique(values)


def ticker_group(config: dict, ticker: str) -> str:
    ticker = ticker.upper()
    for group in config["groups"]:
        if ticker in set(read_group_tickers(config, group)):
            return group
    return "unknown"


def read_price_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["Date"])
    if "Adj Close" in df.columns and "Adj_Close" not in df.columns:
        df = df.rename(columns={"Adj Close": "Adj_Close"})
    if "Adj_Close" not in df.columns:
        df["Adj_Close"] = df["Close"]
    if "High" not in df.columns:
        df["High"] = df["Close"]
    if "Volume" not in df.columns:
        df["Volume"] = 0
    df = df[["Date", "Close", "Adj_Close", "High", "Volume"]].copy()
    df = df.dropna(subset=["Date", "Close", "Adj_Close"]).sort_values("Date").reset_index(drop=True)
    return df


def load_price(config: dict, ticker: str) -> pd.DataFrame:
    path = Path(config["_data_dir"]) / f"{ticker.upper()}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing price data: {path}")
    return read_price_csv(path)


def is_last20_avg_volume(df: pd.DataFrame, is_end: pd.Timestamp) -> float:
    part = df[pd.to_datetime(df["Date"]) <= is_end].copy()
    volume = pd.to_numeric(part["Volume"], errors="coerce").dropna().tail(20)
    return float(volume.mean()) if not volume.empty else 0.0


def screen_tickers(config: dict, groups: list[str]) -> tuple[list[str], pd.DataFrame]:
    tickers = tickers_for_groups(config, groups)
    started_before = pd.Timestamp(config["started_before"])
    is_end = pd.Timestamp(config["is_end"])
    min_volume = float(config.get("min_is_last20_avg_volume", 0.0))
    rows: list[dict[str, object]] = []
    passing: list[str] = []

    for ticker in tickers:
        status = "PASS"
        reason = ""
        start_date = ""
        avg_volume = 0.0
        try:
            df = load_price(config, ticker)
            start_ts = pd.Timestamp(df["Date"].min())
            start_date = start_ts.strftime("%Y-%m-%d")
            avg_volume = is_last20_avg_volume(df, is_end)
            if not start_ts < started_before:
                status = "FAIL"
                reason = f"started {start_date}, not before {started_before.date()}"
            elif avg_volume < min_volume:
                status = "FAIL"
                reason = f"IS last20 avg volume {avg_volume:.0f} < {min_volume:.0f}"
        except Exception as exc:
            status = "FAIL"
            reason = str(exc)

        if status == "PASS":
            passing.append(ticker)
        rows.append(
            {
                "Ticker": ticker,
                "Group": ticker_group(config, ticker),
                "Status": status,
                "Reason": reason,
                "Start Date": start_date,
                "IS Last 20D Avg Volume": round(avg_volume, 2),
                "Started Before": str(started_before.date()),
                "Min IS Last20 Avg Volume": min_volume,
            }
        )

    return passing, pd.DataFrame(rows)


def calc_rsi_wilder(values: np.ndarray, period: int) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    delta = np.diff(arr, prepend=np.nan)
    gain = np.where(delta > 0.0, delta, 0.0)
    loss = np.where(delta < 0.0, -delta, 0.0)
    avg_gain = pd.Series(gain).ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = pd.Series(loss).ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = (100.0 - (100.0 / (1.0 + rs))).to_numpy(dtype=float, copy=True)
    zero_loss = avg_loss.to_numpy(dtype=float) == 0.0
    zero_gain = avg_gain.to_numpy(dtype=float) == 0.0
    rsi[zero_loss & ~zero_gain] = 100.0
    rsi[zero_loss & zero_gain] = 50.0
    return rsi


def year_fraction(start: pd.Timestamp, end: pd.Timestamp) -> float:
    days = max(1, int((pd.Timestamp(end) - pd.Timestamp(start)).days))
    return days / 365.25


def fmt_pct(value: float, digits: int = 1) -> str:
    if not np.isfinite(value):
        return ""
    return f"{value:.{digits}f}%"


def fmt_money(value: float) -> str:
    if not np.isfinite(value):
        return ""
    return f"${value:,.0f}" if value >= 0 else f"-${abs(value):,.0f}"


def fmt_date(value: pd.Timestamp) -> str:
    value = pd.Timestamp(value)
    return f"{value.month}-{value.day}-{str(value.year)[-2:]}"


def drawdown_pct(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    dd = equity / equity.cummax() - 1.0
    return abs(float(dd.min())) * 100.0


def summarize_equity(
    label: str,
    equity: pd.Series,
    invested_pct: pd.Series,
    trades: pd.DataFrame,
    spy: pd.Series,
    start: pd.Timestamp,
    end: pd.Timestamp,
    capital: float,
) -> dict[str, object]:
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)
    eq = equity[(equity.index >= start) & (equity.index <= end)].copy()
    if eq.empty:
        return {"Date": label}
    inv = invested_pct.reindex(eq.index).fillna(0.0)
    period_trades = trades[pd.to_datetime(trades["entry_date"]).between(start, end)].copy() if not trades.empty else pd.DataFrame()
    start_val = float(eq.iloc[0])
    end_val = float(eq.iloc[-1])
    ret_dollar = end_val - start_val
    profit_pct = ret_dollar / capital * 100.0
    years = year_fraction(eq.index[0], eq.index[-1])
    cagr = ((end_val / start_val) ** (1.0 / years) - 1.0) * 100.0 if start_val > 0 and end_val > 0 else 0.0
    tim = float(inv.mean()) if len(inv) else 0.0
    cagr_projection = cagr / (tim / 100.0) if tim > 0 else 0.0
    max_dd = drawdown_pct(eq)
    timar1 = cagr_projection / max_dd if max_dd > 0 else 0.0

    spy_part = spy[(spy.index >= start) & (spy.index <= end)].dropna()
    if spy_part.empty:
        spy_profit = spy_dd = 0.0
    else:
        spy_profit = (float(spy_part.iloc[-1]) / float(spy_part.iloc[0]) - 1.0) * 100.0
        spy_dd = drawdown_pct(spy_part / float(spy_part.iloc[0]) * capital)

    total = len(period_trades)
    pnl = pd.to_numeric(period_trades.get("pnl_pct", pd.Series(dtype=float)), errors="coerce").fillna(0.0)
    wins = pnl > 0
    win_pct = float(wins.mean()) * 100.0 if total else 0.0
    avg_pnl = float(pnl.mean()) if total else 0.0
    avg_win = float(pnl[wins].mean()) if total and wins.any() else 0.0
    losses = pnl[~wins]
    avg_loss_abs = abs(float(losses.mean())) if total and len(losses) else 0.0
    reward_risk = avg_win / avg_loss_abs if avg_loss_abs > 0 else 0.0
    avg_hold = float(pd.to_numeric(period_trades.get("hold_days_cal", pd.Series(dtype=float)), errors="coerce").mean()) if total else 0.0
    max_hold = int(pd.to_numeric(period_trades.get("hold_days_cal", pd.Series(dtype=float)), errors="coerce").max()) if total else 0

    return {
        "Date": label,
        "Daily Non-Overlapping Trades": f"{total} Buys",
        "Selection": "CAGR Pro/S",
        "Overlapping Trades": int(period_trades.get("overlap_count", pd.Series(dtype=int)).sum()) if total else 0,
        "Profit %": fmt_pct(profit_pct, 1),
        "Brian's CAGR % Projection": fmt_pct(cagr_projection, 1),
        "SPY Profit %": fmt_pct(spy_profit, 1),
        "Profit $": fmt_money(ret_dollar),
        "TIMAR1": round(timar1, 2),
        "Max DD %": fmt_pct(max_dd, 1),
        "SPY Max DD": fmt_pct(spy_dd, 1),
        "Win %": fmt_pct(win_pct, 0),
        "Brian's Time In Market %": fmt_pct(tim, 1),
        "Time In Cash%": fmt_pct(100.0 - tim, 1),
        "Total Trades": total,
        "AVG Holding Period": round(avg_hold, 1) if total else "",
        "Max Holding Period": max_hold if total else "",
        "CAGR %": fmt_pct(cagr, 1),
        "W% x AVG P&L% (Trade Eff)": fmt_pct((win_pct / 100.0) * avg_pnl, 2),
        "AVG P&L %": fmt_pct(avg_pnl, 2),
        "Return / Drawdown (CALMAR)": round(profit_pct / max_dd, 2) if max_dd > 0 else "",
        "Reward to Risk Ratio": round(reward_risk, 2) if reward_risk else "",
        "Avg Winning Trade %": fmt_pct(avg_win, 2) if avg_win else "",
    }


def replay_branch(config: dict, branch: Branch, df: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    capital = float(config["capital"])
    allow_reentry = bool(config.get("allow_same_day_reentry", False))
    dates = pd.DatetimeIndex(pd.to_datetime(df["Date"]).dt.normalize())
    close = df["Close"].to_numpy(dtype=float)
    adj_close = df["Adj_Close"].to_numpy(dtype=float)
    high = df["High"].to_numpy(dtype=float)
    adj_factor = np.divide(adj_close, close, out=np.ones_like(adj_close), where=close != 0)
    prev_adj_high = np.roll(high * adj_factor, 1)
    prev_adj_high[0] = np.nan
    rsi = calc_rsi_wilder(adj_close, branch.period)
    valid = np.flatnonzero(np.isfinite(rsi))
    if valid.size == 0:
        return pd.Series(dtype=float, name=branch.condition), pd.DataFrame()

    start_idx = max(int(valid[0]) + 1, 1)
    realized = 0.0
    in_trade = False
    entry_adj = 0.0
    entry_close = 0.0
    entry_date: pd.Timestamp | None = None
    daily: dict[pd.Timestamp, float] = {}
    trades: list[dict[str, object]] = []

    for i in range(start_idx, len(df)):
        cur_date = pd.Timestamp(dates[i]).normalize()
        cur_adj = float(adj_close[i])
        cur_close = float(close[i])
        cur_rsi = float(rsi[i]) if pd.notna(rsi[i]) else float("nan")
        if not np.isfinite(cur_rsi):
            continue

        exited_today = False
        if in_trade:
            rsi_exit = cur_rsi > branch.threshold
            qs_exit = bool(np.isfinite(prev_adj_high[i]) and cur_adj > prev_adj_high[i])
            if rsi_exit or qs_exit:
                pnl_pct = (cur_adj - entry_adj) / entry_adj * 100.0
                pnl_dollar = pnl_pct / 100.0 * capital
                realized += pnl_dollar
                trades.append(
                    {
                        "condition": branch.condition,
                        "ticker": branch.ticker,
                        "entry_date": entry_date,
                        "exit_date": cur_date,
                        "entry_price": round(entry_close, 4),
                        "exit_price": round(cur_close, 4),
                        "hold_days_cal": int((cur_date - entry_date).days) if entry_date is not None else 0,
                        "pnl_pct": round(pnl_pct, 4),
                        "pnl_dollar": round(pnl_dollar, 2),
                        "exit_reason": "QS" if qs_exit and not rsi_exit else "RSI",
                    }
                )
                in_trade = False
                entry_adj = 0.0
                entry_close = 0.0
                entry_date = None
                exited_today = True

        if (not in_trade) and (allow_reentry or not exited_today) and cur_rsi < branch.threshold:
            in_trade = True
            entry_adj = cur_adj
            entry_close = cur_close
            entry_date = cur_date

        unrealized = ((cur_adj - entry_adj) / entry_adj * capital) if in_trade and entry_adj > 0.0 and not (entry_date == cur_date) else 0.0
        daily[cur_date] = realized + unrealized

    if in_trade and entry_date is not None and entry_adj > 0:
        final_date = pd.Timestamp(dates[-1]).normalize()
        final_adj = float(adj_close[-1])
        final_close = float(close[-1])
        pnl_pct = (final_adj - entry_adj) / entry_adj * 100.0
        pnl_dollar = pnl_pct / 100.0 * capital
        trades.append(
            {
                "condition": branch.condition,
                "ticker": branch.ticker,
                "entry_date": entry_date,
                "exit_date": final_date,
                "entry_price": round(entry_close, 4),
                "exit_price": round(final_close, 4),
                "hold_days_cal": int((final_date - entry_date).days),
                "pnl_pct": round(pnl_pct, 4),
                "pnl_dollar": round(pnl_dollar, 2),
                "exit_reason": "OPEN_EOP",
            }
        )

    curve = pd.Series(daily, name=branch.condition, dtype=float).sort_index()
    trades_df = pd.DataFrame(trades)
    if not trades_df.empty:
        trades_df["entry_date"] = pd.to_datetime(trades_df["entry_date"]).dt.normalize()
        trades_df["exit_date"] = pd.to_datetime(trades_df["exit_date"]).dt.normalize()
    return curve, trades_df


def score_period_thresholds(config: dict, ticker: str, df: pd.DataFrame, period: int) -> list[dict[str, object]]:
    capital = float(config["capital"])
    allow_reentry = bool(config.get("allow_same_day_reentry", False))
    thresholds = np.arange(int(config["threshold_min"]), int(config["threshold_max"]) + 1, dtype=float)
    dates = pd.DatetimeIndex(pd.to_datetime(df["Date"]).dt.normalize())
    close = df["Close"].to_numpy(dtype=float)
    adj_close = df["Adj_Close"].to_numpy(dtype=float)
    high = df["High"].to_numpy(dtype=float)

    adj_factor = np.divide(adj_close, close, out=np.ones_like(adj_close), where=close != 0)
    prev_adj_high = np.roll(high * adj_factor, 1)
    prev_adj_high[0] = np.nan
    rsi = calc_rsi_wilder(adj_close, period)
    valid = np.flatnonzero(np.isfinite(rsi))
    if valid.size == 0:
        return []

    start_idx = max(int(valid[0]) + 1, 1)
    if start_idx >= len(df):
        return []

    n_days = len(df) - start_idx
    n_thr = len(thresholds)
    in_trade = np.zeros(n_thr, dtype=bool)
    entry_price = np.zeros(n_thr, dtype=float)
    realized = np.zeros(n_thr, dtype=float)
    trade_count = np.zeros(n_thr, dtype=np.int32)
    win_count = np.zeros(n_thr, dtype=np.int32)
    pnl_sum = np.zeros(n_thr, dtype=float)
    equity = np.empty((n_days, n_thr), dtype=float)
    invested = np.empty((n_days, n_thr), dtype=bool)

    for out_idx, i in enumerate(range(start_idx, len(df))):
        cur_adj = float(adj_close[i])
        cur_rsi = float(rsi[i]) if pd.notna(rsi[i]) else float("nan")

        invested_today = in_trade.copy()
        if not np.isfinite(cur_rsi):
            unrealized = np.zeros(n_thr, dtype=float)
            live = in_trade & (entry_price > 0.0)
            unrealized[live] = (cur_adj - entry_price[live]) / entry_price[live] * capital
            equity[out_idx, :] = capital + realized + unrealized
            invested[out_idx, :] = invested_today
            continue

        rsi_exit = cur_rsi > thresholds
        qs_exit = bool(np.isfinite(prev_adj_high[i]) and cur_adj > prev_adj_high[i])
        exit_now = in_trade & (rsi_exit | qs_exit)
        exited_today = exit_now.copy()
        if exit_now.any():
            pnl_pct = (cur_adj - entry_price[exit_now]) / entry_price[exit_now] * 100.0
            pnl_dollar = pnl_pct / 100.0 * capital
            realized[exit_now] += pnl_dollar
            trade_count[exit_now] += 1
            win_count[exit_now] += (pnl_pct > 0.0).astype(np.int32)
            pnl_sum[exit_now] += pnl_pct
            in_trade[exit_now] = False
            entry_price[exit_now] = 0.0

        entry_signal = cur_rsi < thresholds
        if allow_reentry:
            enter_now = (~in_trade) & entry_signal
        else:
            enter_now = (~in_trade) & entry_signal & (~exited_today)
        if enter_now.any():
            in_trade[enter_now] = True
            entry_price[enter_now] = cur_adj

        unrealized = np.zeros(n_thr, dtype=float)
        live = in_trade & (entry_price > 0.0)
        unrealized[live] = (cur_adj - entry_price[live]) / entry_price[live] * capital
        # New entries have zero same-day P&L because entry is at today's close.
        unrealized[enter_now] = 0.0
        equity[out_idx, :] = capital + realized + unrealized
        invested[out_idx, :] = invested_today

    # Match detailed replay: open positions at end-of-period are treated as
    # OPEN_EOP trades for trade count and win-rate purposes.
    final_live = in_trade & (entry_price > 0.0)
    if final_live.any():
        final_adj = float(adj_close[-1])
        pnl_pct = (final_adj - entry_price[final_live]) / entry_price[final_live] * 100.0
        trade_count[final_live] += 1
        win_count[final_live] += (pnl_pct > 0.0).astype(np.int32)
        pnl_sum[final_live] += pnl_pct

    equity_index = dates[start_idx:]
    years = year_fraction(pd.Timestamp(equity_index[0]), pd.Timestamp(equity_index[-1]))
    end_equity = equity[-1, :]
    cagr = np.full(n_thr, -100.0, dtype=float)
    valid_equity = end_equity > 0.0
    cagr[valid_equity] = ((end_equity[valid_equity] / capital) ** (1.0 / years) - 1.0) * 100.0
    peaks = np.maximum.accumulate(equity, axis=0)
    dd = np.where(peaks > 0.0, equity / peaks - 1.0, 0.0)
    max_dd = np.abs(dd.min(axis=0)) * 100.0
    tim = invested.mean(axis=0) * 100.0
    cagr_projection = np.zeros(n_thr, dtype=float)
    tim_mask = tim > 0.0
    cagr_projection[tim_mask] = cagr[tim_mask] / (tim[tim_mask] / 100.0)
    timar1 = np.zeros(n_thr, dtype=float)
    dd_mask = max_dd > 0.0
    timar1[dd_mask] = cagr_projection[dd_mask] / max_dd[dd_mask]
    win_pct = np.zeros(n_thr, dtype=float)
    trade_mask = trade_count > 0
    win_pct[trade_mask] = win_count[trade_mask] / trade_count[trade_mask] * 100.0
    profit_pct = (end_equity - capital) / capital * 100.0

    rows: list[dict[str, object]] = []
    min_trades = int(config["min_is_trades"])
    min_cagr_projection = float(config["min_is_cagr_projection"])
    for idx, threshold in enumerate(thresholds.astype(int)):
        if int(trade_count[idx]) < min_trades:
            continue
        if float(cagr_projection[idx]) < min_cagr_projection:
            continue
        rows.append(
            {
                "Condition": f"{period}d RSI {ticker} LT{threshold}",
                "Ticker": ticker,
                "Group": ticker_group(config, ticker),
                "Period": period,
                "Threshold": int(threshold),
                "Exit": "QS / RSI",
                "IS Profit %": fmt_pct(float(profit_pct[idx]), 1),
                "IS CAGR Projection": fmt_pct(float(cagr_projection[idx]), 1),
                "IS TIMAR1": round(float(timar1[idx]), 2),
                "IS Win %": fmt_pct(float(win_pct[idx]), 1),
                "IS Max DD %": fmt_pct(float(max_dd[idx]), 1),
                "IS Total Trades": int(trade_count[idx]),
                "IS Time In Market %": fmt_pct(float(tim[idx]), 1),
            }
        )
    return rows


def branch_is_scores(config: dict, ticker: str) -> list[dict[str, object]]:
    df = load_price(config, ticker)
    is_df = df[pd.to_datetime(df["Date"]) <= pd.Timestamp(config["is_end"])].copy()
    rows: list[dict[str, object]] = []
    for period in range(int(config["period_min"]), int(config["period_max"]) + 1):
        rows.extend(score_period_thresholds(config, ticker, is_df, period))
    return rows


def score_ticker_worker(args: tuple[dict, str]) -> tuple[str, list[dict[str, object]], float]:
    config, ticker = args
    started = time.time()
    return ticker, branch_is_scores(config, ticker), time.time() - started


def build_branch_pool(config: dict, groups: list[str], tickers: list[str] | None = None) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    tickers = tickers if tickers is not None else tickers_for_groups(config, groups)
    started = time.time()
    workers = max(1, min(len(tickers), (os.cpu_count() or 4) - 1))
    print(
        f"Building corrected branch pool | tickers={len(tickers)} | "
        f"workers={workers} | "
        f"periods={config['period_min']}-{config['period_max']} | "
        f"thresholds={config['threshold_min']}-{config['threshold_max']} | "
        f"min IS trades={config['min_is_trades']} | min IS CAGR Projection={config['min_is_cagr_projection']}%",
        flush=True,
    )
    completed: dict[str, list[dict[str, object]]] = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(score_ticker_worker, (config, ticker)): ticker for ticker in tickers}
        for i, future in enumerate(as_completed(futures), start=1):
            ticker, ticker_rows, ticker_elapsed = future.result()
            completed[ticker] = ticker_rows
            elapsed = time.time() - started
            eta = elapsed / i * (len(tickers) - i) if i else 0.0
            print(
                f"[BRANCH {i}/{len(tickers)}] {ticker}: pass={len(ticker_rows)} | "
                f"ticker={ticker_elapsed/60:.1f}m | elapsed={elapsed/60:.1f}m | ETA={eta/60:.1f}m",
                flush=True,
            )
    for ticker in tickers:
        rows.extend(completed.get(ticker, []))
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame["_score"] = frame["IS CAGR Projection"].astype(str).str.replace("%", "", regex=False).astype(float)
    frame = frame.drop_duplicates("Condition").sort_values(["_score", "Condition"], ascending=[False, True])
    frame = frame.drop(columns=["_score"]).reset_index(drop=True)
    frame.insert(0, "Rank", range(1, len(frame) + 1))
    return frame


def apply_system_filters(config: dict, branch_pool: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    frame = branch_pool.copy()
    frame["Group"] = frame["Group"].astype(str)
    frame["IS TIMAR1 Num"] = pd.to_numeric(frame["IS TIMAR1"], errors="coerce").fillna(0.0)
    frame["IS CAGR Projection Num"] = frame["IS CAGR Projection"].astype(str).str.replace("%", "", regex=False).astype(float)
    frame["IS Max DD Num"] = frame["IS Max DD %"].astype(str).str.replace("%", "", regex=False).astype(float)
    nonlev = frame["Group"].isin(["nonlev_old", "nonlev_new"])
    frame = frame[(~nonlev) | frame["IS TIMAR1 Num"].ge(float(config["nonlev_min_is_timar1"]))].copy()
    leverage_map = {row["Condition"]: 1.0 for _, row in frame.iterrows()}
    eligible_2x = (
        frame["Group"].isin(["nonlev_old", "nonlev_new"])
        & frame["IS CAGR Projection Num"].ge(float(config["nonlev_2x_min_is_cagr_projection"]))
        & frame["IS Max DD Num"].le(float(config["nonlev_2x_max_is_dd"]))
    )
    for condition in frame.loc[eligible_2x, "Condition"]:
        leverage_map[str(condition)] = 2.0
    return frame.reset_index(drop=True), leverage_map


def load_branches_from_pool(frame: pd.DataFrame) -> list[Branch]:
    branches: list[Branch] = []
    for condition in frame["Condition"]:
        match = CONDITION_RE.fullmatch(str(condition))
        if not match:
            raise ValueError(f"Bad condition: {condition}")
        period, ticker, threshold = match.groups()
        branches.append(Branch(ticker=ticker, period=int(period), threshold=int(threshold)))
    return branches


def replay_branch_pool(config: dict, frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, pd.Series], dict[str, pd.DataFrame]]:
    rows: list[pd.DataFrame] = []
    curves: dict[str, pd.Series] = {}
    trades_by_branch: dict[str, pd.DataFrame] = {}
    branches = load_branches_from_pool(frame)
    scores = dict(zip(frame["Condition"], frame["IS CAGR Projection Num"] if "IS CAGR Projection Num" in frame.columns else frame["IS CAGR Projection"].astype(str).str.replace("%", "", regex=False).astype(float)))
    oos_start = pd.Timestamp(config["oos_start"])
    for i, branch in enumerate(branches, start=1):
        df = load_price(config, branch.ticker)
        curve, trades = replay_branch(config, branch, df)
        if curve.empty or trades.empty:
            continue
        trades = trades[trades["entry_date"] >= oos_start].copy()
        if trades.empty:
            continue
        trades["score"] = float(scores[branch.condition])
        trades["component"] = branch.condition
        trades["trade_id"] = [f"{branch.condition}__{idx}" for idx in range(len(trades))]
        rows.append(trades)
        curves[branch.condition] = curve
        trades_by_branch[branch.condition] = trades
        if i % 100 == 0 or i == len(branches):
            print(f"[REPLAY {i}/{len(branches)}] signal rows={sum(len(r) for r in rows):,}", flush=True)
    if not rows:
        return pd.DataFrame(), curves, trades_by_branch
    raw = pd.concat(rows, ignore_index=True).sort_values(["entry_date", "score", "component"], ascending=[True, False, True])
    return raw.reset_index(drop=True), curves, trades_by_branch


def select_one_per_day(raw: pd.DataFrame) -> pd.DataFrame:
    selected = raw.sort_values(["entry_date", "score", "component"], ascending=[True, False, True], kind="stable")
    overlap = selected.groupby("entry_date").size().sub(1)
    selected = selected.drop_duplicates("entry_date", keep="first").copy()
    selected["overlap_count"] = selected["entry_date"].map(overlap).fillna(0).astype(int)
    return selected.reset_index(drop=True)


def apply_leverage_to_curves(curves: dict[str, pd.Series], leverage_map: dict[str, float]) -> dict[str, pd.Series]:
    return {name: curve.astype(float) * float(leverage_map.get(name, 1.0)) for name, curve in curves.items()}


def build_portfolio(
    config: dict,
    selected: pd.DataFrame,
    curves: dict[str, pd.Series],
    leverage_map: dict[str, float],
) -> tuple[pd.Series, pd.Series, pd.DataFrame, pd.Series]:
    capital = float(config["capital"])
    selected = selected.copy()
    curves = apply_leverage_to_curves(curves, leverage_map)
    used = sorted(set(selected["component"]))
    index = pd.Index([])
    for component in used:
        index = index.union(curves[component].index)
    index = pd.DatetimeIndex(index).sort_values()
    curve_df = pd.DataFrame({component: curves[component].reindex(index).ffill().fillna(0.0) for component in used}, index=index)
    daily_pnl = curve_df.diff().fillna(0.0)
    trade_id_df = pd.DataFrame("", index=index, columns=used)
    meta: dict[str, dict[str, object]] = {}
    for _, row in selected.iterrows():
        component = str(row["component"])
        trade_id = str(row["trade_id"])
        entry = pd.Timestamp(row["entry_date"]).normalize()
        exit_date = pd.Timestamp(row["exit_date"]).normalize()
        mask = (trade_id_df.index > entry) & (trade_id_df.index <= exit_date)
        trade_id_df.loc[mask, component] = trade_id
        meta[trade_id] = row.to_dict()

    equity_values: list[float] = []
    invested_values: list[float] = []
    open_counts: list[int] = []
    active_states: dict[str, dict[str, object]] = {}
    equity = capital
    for dt in index:
        ids = trade_id_df.loc[dt]
        active_components = [component for component in used if ids[component] != ""]
        weight = 1.0 / len(active_components) if active_components else 0.0
        day_pnl = 0.0
        for component in active_components:
            trade_id = str(ids[component])
            pnl = float(daily_pnl.at[dt, component]) * weight
            day_pnl += pnl
            state = active_states.setdefault(
                trade_id,
                {
                    "condition": meta[trade_id]["condition"],
                    "component": component,
                    "entry_date": meta[trade_id]["entry_date"],
                    "exit_date": meta[trade_id]["exit_date"],
                    "hold_days_cal": meta[trade_id].get("hold_days_cal", ""),
                    "exit_reason": meta[trade_id].get("exit_reason", ""),
                    "overlap_count": int(meta[trade_id].get("overlap_count", 0)),
                    "pnl_dollar": 0.0,
                },
            )
            state["pnl_dollar"] = float(state["pnl_dollar"]) + pnl
        equity += day_pnl
        equity_values.append(equity)
        invested_values.append(100.0 if active_components else 0.0)
        open_counts.append(len(active_components))

    trades = pd.DataFrame(active_states.values())
    if not trades.empty:
        trades["entry_date"] = pd.to_datetime(trades["entry_date"]).dt.normalize()
        trades["exit_date"] = pd.to_datetime(trades["exit_date"]).dt.normalize()
        trades["pnl_dollar"] = pd.to_numeric(trades["pnl_dollar"], errors="coerce").fillna(0.0).round(2)
        trades["pnl_pct"] = (trades["pnl_dollar"] / capital * 100.0).round(4)
        trades = trades.sort_values(["entry_date", "condition"]).reset_index(drop=True)
    return (
        pd.Series(equity_values, index=index, name="Equity"),
        pd.Series(invested_values, index=index, name="InvestedPct"),
        trades,
        pd.Series(open_counts, index=index, name="OpenTrades"),
    )


def portfolio_report_rows(config: dict, equity: pd.Series, invested: pd.Series, trades: pd.DataFrame) -> list[dict[str, object]]:
    spy = load_price(config, "SPY").set_index("Date")["Adj_Close"].astype(float).sort_index()
    start = pd.Timestamp(config["oos_start"])
    end = pd.Timestamp(equity.index[-1])
    rows = [summarize_equity("2020-2026", equity, invested, trades, spy, start, end, float(config["capital"]))]
    for year in range(end.year, start.year - 1, -1):
        rows.append(summarize_equity(str(year), equity, invested, trades, spy, pd.Timestamp(year, 1, 1), min(pd.Timestamp(year, 12, 31), end), float(config["capital"])))
    return rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        pd.DataFrame().to_csv(path, index=False, encoding="utf-8-sig")
        return
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
