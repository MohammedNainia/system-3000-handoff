from __future__ import annotations

import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

os.environ.setdefault("RUN_MIN_TIME_IN_MARKET", "2.0")
os.environ.setdefault("RUN_MIN_TRADES", "30")
os.environ.setdefault("RUN_SINGLE_TICKER_MIN_TRADES", "30")

ROOT = Path(__file__).resolve().parent
MB_SCRIPTS = ROOT.parent / "Automation Code" / "MB Systems" / "matrix_bt" / "scripts"
if str(MB_SCRIPTS) not in sys.path:
    sys.path.append(str(MB_SCRIPTS))

import run_backtester as rb  # type: ignore
import run_best1_single_level_lt_custom as opt  # type: ignore
import serenity_side_backtest_mb as sf
from indicators import calc_ema, calc_rsi_wilder, calc_sma  # type: ignore
from run_selected_branch_portfolio import (  # type: ignore
    SelectedBranch,
    best_ma_to_int,
    best_ma_to_kind,
    load_price_df,
    parse_best_ma_specs,
)


OUTPUT = Path(
    os.environ.get(
        "OPT_BRANCHES_OUTPUT",
        str(ROOT / "New Smaller Systems - Optimised Branches vs Non Optimised Branches.csv"),
    )
)
IS_END_DATE = pd.Timestamp("2022-12-31")
OOS_START_DATE = pd.Timestamp("2023-01-01")
SINGLE_TICKER_START_TICKERS = ["QQQ", "SPY", "DIA", "XLK"]
SF_REPLACEMENT_BASKET = ["SPY", "QQQ", "DIA", "XLK"]
SF_REPLACEMENT_SECONDARY_BASKET = ["SPY", "QQQ", "DIA"]

BRANCH_SCALE = {
    "QQQ": (1.00, 0.00),
    "XLK": (0.75, 0.25),
    "DIA": (0.50, 0.50),
    "SPY": (0.25, 0.75),
}

SECTIONS = [
    {
        "title": "QQQ - NASDAQ",
        "ticker": "QQQ",
        "non_opt": [(10, 28)],
    },
    {
        "title": "SPY -  S&P 500",
        "ticker": "SPY",
        "non_opt": [(10, 26)],
    },
    {
        "title": "DIA - Dow Jones",
        "ticker": "DIA",
        "non_opt": [(10, 24)],
    },
    {
        "title": "XLK - Technology",
        "ticker": "XLK",
        "non_opt": [(10, 29)],
    },
]

CSV_WIDTH = 42


def common_single_ticker_start() -> pd.Timestamp:
    starts: list[pd.Timestamp] = []
    for ticker in SINGLE_TICKER_START_TICKERS:
        df = load_price_df(ticker)
        if df is None or df.empty:
            raise RuntimeError(f"Missing price data for {ticker}")
        starts.append(pd.Timestamp(df["Date"].min()))
    return max(starts)


def trim_to_start_date(df: pd.DataFrame | None, start_date: pd.Timestamp) -> pd.DataFrame | None:
    if df is None or df.empty:
        return df
    out = df.copy()
    out["Date"] = pd.to_datetime(out["Date"])
    out = out[out["Date"] >= start_date].sort_values("Date").reset_index(drop=True)
    return out if not out.empty else None


def fmt_date(value: object) -> str:
    dt = pd.Timestamp(value)
    return f"{dt.month}-{dt.day}-{str(dt.year)[-2:]}"


def clean_text(value: object, default: str = "") -> str:
    if value is None:
        return default
    if isinstance(value, float) and np.isnan(value):
        return default
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return default
    return text


def calc_wilder_atr_from_high_close(adj_high: np.ndarray, adj_close: np.ndarray, window: int) -> np.ndarray:
    prev_close = np.roll(adj_close, 1)
    prev_close[0] = np.nan
    true_range = np.nanmax(
        np.vstack(
            [
                adj_high - adj_close,
                np.abs(adj_high - prev_close),
                np.abs(adj_close - prev_close),
            ]
        ),
        axis=0,
    )
    atr = np.full(len(adj_close), np.nan, dtype=float)
    if len(adj_close) <= window:
        return atr
    atr[window] = np.nanmean(true_range[1 : window + 1])
    for i in range(window + 1, len(adj_close)):
        atr[i] = ((atr[i - 1] * (window - 1)) + true_range[i]) / window
    return atr


def replay_single_branch(branch: SelectedBranch, df: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    dates = pd.DatetimeIndex(df["Date"])
    close = df["Close"].to_numpy(dtype=float)
    adj_close = df["Adj_Close"].to_numpy(dtype=float)
    high = df["High"].to_numpy(dtype=float)
    volume = df["Volume"].to_numpy(dtype=float) if "Volume" in df.columns else np.zeros(len(df), dtype=float)

    rsi = rb.calc_rsi_wilder(adj_close, branch.period)
    ma_specs = branch.best_ma_specs
    if ma_specs is None and branch.best_ma is not None:
        ma_specs = ((str(branch.best_ma_kind or "SMA").upper(), int(branch.best_ma)),)
    ma_arrays: list[np.ndarray] = []
    if ma_specs:
        for kind, window in ma_specs:
            ma_arrays.append(calc_ema(close, int(window)) if str(kind).upper() == "EMA" else calc_sma(close, int(window)))

    adj_factor = np.divide(adj_close, close, out=np.ones_like(adj_close, dtype=float), where=close != 0.0)
    adj_high = high * adj_factor
    prev_adj_high = np.roll(adj_high, 1)
    prev_adj_high[0] = np.nan
    volume_pass = rb.rolling_min_dollar_volume(close, volume, 3) >= rb.MIN_VOLUME
    atr = calc_wilder_atr_from_high_close(adj_high, adj_close, 22) if branch.best_exit == "chandelier_atr_22" else None

    valid_rsi = np.flatnonzero(np.isfinite(rsi))
    if valid_rsi.size == 0:
        raise RuntimeError(f"No valid RSI values for {branch.condition}")
    warmup = max(3, int(valid_rsi[0]))
    for ma in ma_arrays:
        valid_ma = np.flatnonzero(np.isfinite(ma))
        if valid_ma.size == 0:
            raise RuntimeError(f"No valid MA values for {branch.condition}")
        warmup = max(warmup, int(valid_ma[0]))
    if atr is not None:
        valid_atr = np.flatnonzero(np.isfinite(atr))
        if valid_atr.size == 0:
            raise RuntimeError(f"No valid ATR values for {branch.condition}")
        warmup = max(warmup, int(valid_atr[0]))
    start_idx = warmup + 1

    realized = 0.0
    in_trade = False
    entry_adj = 0.0
    entry_close = 0.0
    entry_date: pd.Timestamp | None = None
    entry_highest_adj = 0.0
    daily: dict[pd.Timestamp, float] = {}
    trades: list[dict[str, object]] = []

    for i in range(start_idx, len(df)):
        cur_date = pd.Timestamp(dates[i])
        cur_adj = float(adj_close[i])
        cur_close = float(close[i])
        cur_rsi = float(rsi[i]) if pd.notna(rsi[i]) else float("nan")
        if not np.isfinite(cur_rsi):
            continue

        rsi_exit = cur_rsi > branch.threshold
        qs_exit = bool(np.isfinite(prev_adj_high[i]) and cur_adj > prev_adj_high[i])
        if in_trade:
            if branch.best_exit == "chandelier_atr_22":
                entry_highest_adj = max(entry_highest_adj, float(adj_high[i]))
                stop = entry_highest_adj - (3.0 * float(atr[i])) if atr is not None and np.isfinite(atr[i]) else -np.inf
                exit_now = cur_adj < stop
            elif branch.best_exit == "rsi_only":
                exit_now = rsi_exit
            elif branch.best_exit == "qs_only":
                exit_now = qs_exit
            else:
                exit_now = rsi_exit or qs_exit
            if exit_now:
                pnl_pct = (cur_adj - entry_adj) / entry_adj * 100.0
                pnl_dollar = pnl_pct / 100.0 * rb.CAPITAL
                realized += pnl_dollar
                trades.append(
                    {
                        "ticker": branch.ticker,
                        "condition": branch.condition,
                        "entry_date": entry_date,
                        "entry_price": round(entry_close, 4),
                        "exit_date": cur_date,
                        "exit_price": round(cur_close, 4),
                        "pnl_pct": round(pnl_pct, 4),
                        "pnl_dollar": round(pnl_dollar, 2),
                    }
                )
                in_trade = False
                entry_adj = 0.0
                entry_close = 0.0
                entry_date = None
                entry_highest_adj = 0.0

        ma_ok = True if not ma_arrays else all(np.isfinite(float(ma[i])) and cur_close > float(ma[i]) for ma in ma_arrays)
        if (not in_trade) and ma_ok and bool(volume_pass[i]) and cur_rsi < branch.threshold:
            in_trade = True
            entry_adj = cur_adj
            entry_close = cur_close
            entry_date = cur_date
            entry_highest_adj = float(adj_high[i])

        unrealized = ((cur_adj - entry_adj) / entry_adj * rb.CAPITAL) if in_trade and entry_adj > 0.0 else 0.0
        daily[cur_date] = realized + unrealized

    curve = pd.Series(daily, name=branch.condition, dtype=float).sort_index()
    trades_df = pd.DataFrame(trades)
    if not trades_df.empty:
        trades_df["entry_date"] = pd.to_datetime(trades_df["entry_date"])
        trades_df["exit_date"] = pd.to_datetime(trades_df["exit_date"])
    return curve, trades_df


def build_invested_series(index: pd.Index, trades_df: pd.DataFrame) -> pd.Series:
    invested = pd.Series(0.0, index=index, name="InvestedPct")
    if trades_df.empty:
        return invested
    for _, trade in trades_df.iterrows():
        mask = (invested.index >= pd.to_datetime(trade["entry_date"])) & (invested.index <= pd.to_datetime(trade["exit_date"]))
        invested.loc[mask] = 100.0
    return invested


def format_money(value: float) -> str:
    return f"${value:,.0f}" if value >= 0 else f"-${abs(value):,.0f}"


def compute_spy_slice_metrics(spy_adj: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> tuple[str, str]:
    spy_slice = spy_adj[(spy_adj.index >= start) & (spy_adj.index <= end)].dropna()
    if spy_slice.empty:
        return "", ""
    start_price = float(spy_slice.iloc[0])
    end_price = float(spy_slice.iloc[-1])
    profit_pct = ((end_price - start_price) / start_price) * 100.0 if start_price > 0.0 else 0.0
    spy_curve = spy_slice / start_price
    dd = spy_curve / spy_curve.cummax() - 1.0
    max_dd_pct = abs(float(dd.min())) * 100.0 if len(dd) else 0.0
    return rb.fmt_pct(profit_pct, 0), rb.fmt_pct(max_dd_pct, 0)


def summarize_slice(
    equity: pd.Series,
    invested_pct: pd.Series,
    trades_df: pd.DataFrame,
    spy_adj: pd.Series,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> dict[str, object]:
    eq_part = equity[(equity.index >= start) & (equity.index <= end)].copy()
    if eq_part.empty:
        raise RuntimeError(f"No equity rows for {start.date()} to {end.date()}")
    inv_part = invested_pct.reindex(eq_part.index).fillna(0.0)
    start_val = float(eq_part.iloc[0])
    end_val = float(eq_part.iloc[-1])
    years = rb.year_fraction(eq_part.index[0], eq_part.index[-1])
    profit_pct = ((end_val - start_val) / start_val) * 100.0 if start_val > 0.0 else 0.0
    cagr = ((end_val / start_val) ** (1.0 / years) - 1.0) * 100.0 if start_val > 0.0 and end_val > 0.0 and years > 0.0 else 0.0
    dd = eq_part / eq_part.cummax() - 1.0
    max_dd_pct = abs(float(dd.min())) * 100.0 if len(dd) else 0.0
    tim_pct = float(inv_part.mean()) if len(inv_part) else 0.0
    time_in_cash_pct = 100.0 - tim_pct
    timar = cagr / (tim_pct / 100.0) if tim_pct > 0.0 else 0.0
    timar1 = timar / max_dd_pct if max_dd_pct > 0.0 else (float("inf") if timar > 0.0 else 0.0)
    rtdd = cagr / max_dd_pct if max_dd_pct > 0.0 else (float("inf") if cagr > 0.0 else 0.0)
    cagr_projection = cagr / (tim_pct / 100.0) if tim_pct > 0.0 else 0.0

    if trades_df.empty:
        period_trades = pd.DataFrame()
    else:
        exits = pd.to_datetime(trades_df["exit_date"])
        period_trades = trades_df[(exits >= eq_part.index[0]) & (exits <= eq_part.index[-1])].copy()

    total_trades = len(period_trades)
    months = max(((eq_part.index[-1] - eq_part.index[0]).days / 30.4375), 1.0)
    avg_trades_per_month = total_trades / months
    avg_trades_per_day = total_trades / max(len(eq_part), 1)
    holding_periods: list[int] = []

    if period_trades.empty:
        win_pct = avg_pnl_pct = avg_profit_per_trade_pct = avg_winning_trade_pct = reward_to_risk = 0.0
    else:
        wins = period_trades[period_trades["pnl_pct"] > 0.0]
        losses = period_trades[period_trades["pnl_pct"] <= 0.0]
        win_pct = float((period_trades["pnl_pct"] > 0.0).mean()) * 100.0
        avg_pnl_pct = float(period_trades["pnl_pct"].mean())
        avg_profit_per_trade_pct = avg_pnl_pct
        avg_winning_trade_pct = float(wins["pnl_pct"].mean()) if not wins.empty else 0.0
        avg_win_dollar = float(wins["pnl_dollar"].mean()) if not wins.empty else 0.0
        avg_loss_dollar = abs(float(losses["pnl_dollar"].mean())) if not losses.empty else 0.0
        reward_to_risk = avg_win_dollar / avg_loss_dollar if avg_loss_dollar > 0.0 else 0.0
        trading_index = pd.DatetimeIndex(equity.index)
        for _, trade in period_trades.iterrows():
            entry = pd.Timestamp(trade["entry_date"])
            exit_ = pd.Timestamp(trade["exit_date"])
            holding_periods.append(int(((trading_index >= entry) & (trading_index <= exit_)).sum()))

    avg_holding_period = float(np.mean(holding_periods)) if holding_periods else 0.0
    max_holding_period = int(max(holding_periods)) if holding_periods else 0

    spy_profit, spy_max_dd = compute_spy_slice_metrics(spy_adj, eq_part.index[0], eq_part.index[-1])
    return {
        "Period Start": fmt_date(eq_part.index[0]),
        "Period End": fmt_date(eq_part.index[-1]),
        "Profit %": rb.fmt_pct(profit_pct, 1),
        "TIMAR1": rb.fmt_ratio(timar1, 1),
        "Max Drawdown %": rb.fmt_pct(max_dd_pct, 1),
        "SPY Max DD": spy_max_dd,
        "Time In Market %": rb.fmt_pct(tim_pct, 1),
        "Time In Cash%": rb.fmt_pct(time_in_cash_pct, 1),
        "TIMAR%": rb.fmt_pct(timar, 1),
        "Total Trades": total_trades,
        "AVG Holding Period": round(avg_holding_period, 1),
        "Max Holding Period": max_holding_period,
        "AVG Trades Per Month": round(avg_trades_per_month, 2),
        "Avg Trades Per Day": round(avg_trades_per_day, 3),
        "CAGR %": rb.fmt_pct(cagr, 1),
        "CAGR % Projection": rb.fmt_pct(cagr_projection, 1),
        "Return $": format_money(end_val - start_val),
        "SPY Profit %": spy_profit,
        "Win %": rb.fmt_pct(win_pct, 0),
        "AVG P&L %": rb.fmt_pct(avg_pnl_pct, 1),
        "Return / Drawdown (CALMAR)": rb.fmt_ratio(rtdd, 1),
        "Reward to Risk Ratio": rb.fmt_ratio(reward_to_risk, 1),
        "Average Profit Per Trade %": rb.fmt_pct(avg_profit_per_trade_pct, 1),
        "Avg Winning Trade %": rb.fmt_pct(avg_winning_trade_pct, 1),
    }


def single_branch_summary(
    ticker: str,
    period: int,
    threshold: int,
    exit_style: str,
    start_date: pd.Timestamp,
    spy_adj: pd.Series,
    best_ma_label: str = "None",
) -> dict[str, dict[str, object]]:
    df = trim_to_start_date(load_price_df(ticker), start_date)
    if df is None or df.empty:
        raise RuntimeError(f"Missing price data for {ticker}")
    branch = SelectedBranch(
        ticker=ticker,
        condition=f"{period}d RSI {ticker} LT{threshold}",
        mode="lt",
        period=period,
        threshold=threshold,
        best_exit=exit_style,
        best_ma=best_ma_to_int(best_ma_label),
        best_ma_kind=best_ma_to_kind(best_ma_label),
        best_ma_specs=parse_best_ma_specs(best_ma_label),
        best_ma_label=best_ma_label,
    )
    curve, trades_df = replay_single_branch(branch, df)
    equity = rb.CAPITAL + curve
    invested = build_invested_series(curve.index, trades_df)
    return {
        "is": summarize_slice(equity, invested, trades_df, spy_adj, pd.Timestamp(curve.index[0]), IS_END_DATE),
        "oos": summarize_slice(equity, invested, trades_df, spy_adj, OOS_START_DATE, pd.Timestamp(curve.index[-1])),
    }


def sf_required_tickers(trigger_ticker: str) -> list[str]:
    return sorted(set(SF_REPLACEMENT_BASKET + [trigger_ticker]))


def replacement_bull_blend(indicators: dict[str, pd.Series], idx: int) -> dict[str, float]:
    return sf.filtered_blend(
        indicators,
        [(SF_REPLACEMENT_BASKET, True), (SF_REPLACEMENT_SECONDARY_BASKET, True)],
        idx,
    )


def load_optimized_selection(ticker: str) -> dict:
    optimized_csv = Path(os.environ.get("OPTIMIZED_SELECTION_CSV", str(opt.OUTPUT)))
    if optimized_csv.exists():
        selected = pd.read_csv(optimized_csv)
        if {"Section", "Ticker", "Condition", "Period", "Threshold", "Best MA"}.issubset(selected.columns):
            selected = selected[(selected["Section"].astype(str) == "Selected Branches") & (selected["Ticker"].astype(str) == ticker)]
        else:
            selected = selected[selected["Ticker"].astype(str) == ticker]
        if not selected.empty:
            row = selected.iloc[0].to_dict()
            return {
                "Ticker": ticker,
                "Condition": str(row["Condition"]),
                "Period": int(float(row["Period"])),
                "Threshold": int(float(row["Threshold"])),
                "Best Exit": clean_text(row.get("Best Exit"), "None"),
                "Best MA": clean_text(row.get("Best MA"), "None"),
                "Optimizer Time In Market Used": clean_text(row.get("Time In Market %")),
                "Optimizer TIMAR Used": clean_text(row.get("IS TIMAR (IS all Time)")) or clean_text(row.get("TIMAR%")),
                "Optimizer CAGR Used": clean_text(row.get("CAGR %")),
                "Optimizer Trades Used": clean_text(row.get("Total Trades")),
            }

    print(f"[{ticker}] optimizer output missing/stale; calculating optimized branch", flush=True)
    best = opt.choose_best_lt_branch_for_ticker(ticker)
    if best is None:
        raise RuntimeError(f"No optimized branch found for {ticker} with current filters.")
    return best


def sf_branch_summary(ticker: str, period: int, threshold: int, spy_adj: pd.Series) -> dict[str, dict[str, object]]:
    risk_scale, bnd_weight = BRANCH_SCALE[ticker]
    required = sf_required_tickers(ticker)
    start = max(pd.Timestamp(sf.load_price_df(t)["Date"].min()) for t in required)

    original_start = sf.START_DATE
    original_compute_target = sf.compute_target
    try:
        sf.START_DATE = start
        master = sf.build_master_frame(required)
        master = master[master["Date"] >= start].reset_index(drop=True)
        indicators: dict[str, pd.Series] = {}
        for item in required:
            indicators[f"{item}_Adj_Close"] = master[f"{item}_Adj_Close"].astype(float).reset_index(drop=True)
            indicators[f"{item}_Close"] = master[f"{item}_Close"].astype(float).reset_index(drop=True)

        trigger_adj = indicators[f"{ticker}_Adj_Close"].to_numpy(dtype=float)
        indicators[f"{ticker}_RSI_{period}"] = pd.Series(calc_rsi_wilder(trigger_adj, period))
        for item in set(SF_REPLACEMENT_BASKET + SF_REPLACEMENT_SECONDARY_BASKET):
            adj = indicators[f"{item}_Adj_Close"]
            for window in sf.RANK_WINDOWS:
                indicators[f"{item}_RSI_{window}"] = pd.Series(calc_rsi_wilder(adj.to_numpy(dtype=float), window))
                indicators[f"{item}_VOL_{window}"] = sf.rolling_volatility(adj, window)
                indicators[f"{item}_CRETURN_{window}"] = sf.cumulative_return(adj, window)

        def compute_target(_side: str, active_indicators: dict[str, pd.Series], idx: int) -> dict[str, float]:
            value = active_indicators[f"{ticker}_RSI_{period}"].iloc[idx]
            if pd.isna(value) or float(value) >= threshold:
                return {}
            base = replacement_bull_blend(active_indicators, idx)
            if risk_scale >= 0.999 and bnd_weight <= 0.001:
                return base
            # BND is also replaced by the same non-levered basket, so the active
            # branch remains fully allocated to SPY/QQQ/DIA/XLK.
            return base

        sf.compute_target = compute_target
        _full, _yearly, equity_df, trades_df = sf.run_side_backtest("long_only", master, indicators)
    finally:
        sf.compute_target = original_compute_target
        sf.START_DATE = original_start

    equity = equity_df.copy()
    equity["Date"] = pd.to_datetime(equity["Date"])
    equity_series = equity.set_index("Date")["Equity"].astype(float).sort_index()
    invested = equity.set_index("Date")["InvestedPct"].astype(float).sort_index()
    return {
        "is": summarize_slice(equity_series, invested, trades_df, spy_adj, start, IS_END_DATE),
        "oos": summarize_slice(equity_series, invested, trades_df, spy_adj, OOS_START_DATE, pd.Timestamp(equity_series.index[-1])),
    }


def blank_row() -> list[object]:
    return [""] * CSV_WIDTH


def metric_row(
    label: str,
    condition: str,
    best_exit: str,
    best_ma: str,
    summary: dict[str, object],
    optimizer_used: dict[str, object] | None = None,
) -> list[object]:
    row = blank_row()
    row[0] = label
    row[1] = condition
    row[2] = summary["Period Start"]
    row[3] = summary["Period End"]
    row[4] = best_exit
    row[5] = best_ma
    for i in range(6, 12):
        row[i] = "TRUE"
    row[14] = summary["TIMAR1"]
    row[15] = summary["Max Drawdown %"]
    row[16] = summary["SPY Max DD"]
    row[17] = summary["Time In Market %"]
    row[18] = summary["Time In Cash%"]
    row[19] = summary["TIMAR%"]
    row[20] = summary["Total Trades"]
    row[21] = summary["AVG Holding Period"]
    row[22] = summary["Max Holding Period"]
    row[23] = summary["AVG Trades Per Month"]
    row[24] = summary["Avg Trades Per Day"]
    row[25] = summary["CAGR %"]
    row[26] = summary["CAGR % Projection"]
    row[27] = summary["Return $"]
    row[28] = summary["SPY Profit %"]
    row[29] = summary["Win %"]
    row[30] = summary["AVG P&L %"]
    row[31] = summary["Return / Drawdown (CALMAR)"]
    row[32] = summary["Reward to Risk Ratio"]
    row[33] = summary["Average Profit Per Trade %"]
    row[34] = summary["Avg Winning Trade %"]
    row[35] = summary["Profit %"]
    if optimizer_used:
        row[36] = clean_text(optimizer_used.get("Best Exit"))
        row[37] = clean_text(optimizer_used.get("Best MA"), "None")
        row[38] = clean_text(optimizer_used.get("Optimizer Time In Market Used"))
        row[39] = clean_text(optimizer_used.get("Optimizer TIMAR Used"))
        row[40] = clean_text(optimizer_used.get("Optimizer CAGR Used"))
        row[41] = clean_text(optimizer_used.get("Optimizer Trades Used"))
    return row


def main() -> int:
    single_start = common_single_ticker_start()
    spy_df = trim_to_start_date(load_price_df("SPY"), single_start)
    if spy_df is None or spy_df.empty:
        raise RuntimeError("Missing SPY benchmark data")
    spy_adj = spy_df.set_index("Date")["Adj_Close"].astype(float).sort_index()

    rows: list[list[object]] = [
        ["", "", "", "", "", "", "Optimised Branches vs Non Optimised Branches"] + [""] * (CSV_WIDTH - 7),
        blank_row(),
        blank_row(),
        blank_row(),
        ["", "", "", "", "", "", "Selection Details", "", "", "", "", "", "", "", "Metrics"] + [""] * (CSV_WIDTH - 15),
        [
            "",
            "Condition",
            "Period Start",
            "Period End",
            "Best Exit",
            "Best MA",
            "Date Filter",
            "Volume Filter",
            "Time In Market",
            "Trades Filter",
            "Max DD",
            "Highest TIMAR1",
            "",
            "",
            "TIMAR1",
            "Max DD %",
            "SPY Max DD",
            "Time In Market %",
            "Time In Cash%",
            "TIMAR%",
            "Total Trades",
            "AVG Holding Period",
            "Max Holding Period",
            "AVG Trades Per Month",
            "Avg Trades Per Day",
            "CAGR %",
            "CAGR % Projection",
            "Return $",
            "SPY Profit %",
            "Win %",
            "AVG P&L %",
            "Return / Drawdown (CALMAR)",
            "Reward to Risk Ratio",
            "Average Profit Per Trade %",
            "Avg Winning Trade %",
            "Profit %",
            "Optimizer Selected Exit",
            "Optimizer Selected MA",
            "Optimizer Time In Market Used",
            "Optimizer TIMAR Used",
            "Optimizer CAGR Used",
            "Optimizer Trades Used",
        ],
    ]

    for section in SECTIONS:
        ticker = str(section["ticker"])
        print(f"[{ticker}] building rows", flush=True)
        rows.append([section["title"]] + [""] * (CSV_WIDTH - 1))
        rows.append(["In Sample"] + [""] * (CSV_WIDTH - 1))

        non_opt_summaries: list[tuple[str, str, dict[str, dict[str, object]]]] = []
        for period, threshold in section["non_opt"]:
            condition = f"{period}d RSI {ticker} LT{threshold}"
            rsi_summary = single_branch_summary(ticker, period, threshold, "rsi_only", single_start, spy_adj)
            qs_rsi_summary = single_branch_summary(ticker, period, threshold, "rsi_or_qs", single_start, spy_adj)
            non_opt_summaries.append((condition, "RSI", rsi_summary))
            non_opt_summaries.append((condition, "QS / RSI", qs_rsi_summary))
        for idx, (condition, exit_label, summary) in enumerate(non_opt_summaries):
            rows.append(metric_row("Non-OPT" if idx == 0 else "", condition, exit_label, "", summary["is"]))

        rows.append(blank_row())

        best = load_optimized_selection(ticker)
        opt_period = int(best["Period"])
        opt_threshold = int(best["Threshold"])
        opt_best_ma = str(best.get("Best MA", "") or "None").strip() or "None"
        opt_condition = f"{opt_period}d RSI {ticker} LT{opt_threshold}"
        optimized_specs = [
            ("RSI", opt_best_ma, single_branch_summary(ticker, opt_period, opt_threshold, "rsi_only", single_start, spy_adj, opt_best_ma)),
            ("QS / RSI", opt_best_ma, single_branch_summary(ticker, opt_period, opt_threshold, "rsi_or_qs", single_start, spy_adj, opt_best_ma)),
        ]
        for idx, (exit_label, best_ma, summary) in enumerate(optimized_specs):
            rows.append(metric_row("Optimized Br" if idx == 0 else "", opt_condition, exit_label, best_ma, summary["is"], best))

        rows.append(blank_row())
        rows.append(["Out Of Sample"] + [""] * (CSV_WIDTH - 1))

        for idx, (condition, exit_label, summary) in enumerate(non_opt_summaries):
            rows.append(metric_row("Non-OPT" if idx == 0 else "", condition, exit_label, "", summary["oos"]))

        rows.append(blank_row())
        rows.append(blank_row())

        for idx, (exit_label, best_ma, summary) in enumerate(optimized_specs):
            rows.append(metric_row("Optimized Br" if idx == 0 else "", opt_condition, exit_label, best_ma, summary["oos"], best))

        rows.append(blank_row())

    pd.DataFrame(rows).to_csv(OUTPUT, index=False, header=False, encoding="utf-8-sig")
    print(f"Wrote {OUTPUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
