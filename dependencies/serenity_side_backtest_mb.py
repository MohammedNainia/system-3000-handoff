from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
MB_ROOT = ROOT.parent / "Automation Code" / "MB Systems"
MB_MATRIX_SCRIPTS = MB_ROOT / "matrix_bt" / "scripts"
if str(MB_MATRIX_SCRIPTS) not in sys.path:
    sys.path.append(str(MB_MATRIX_SCRIPTS))

from indicators import calc_ema, calc_rsi_wilder, calc_sma  # type: ignore  # noqa: E402
import run_backtester as rb  # type: ignore  # noqa: E402


START_DATE = pd.Timestamp("2015-01-01")
INITIAL_CAPITAL = 100_000.0
SLIPPAGE_BPS = 5.0
REBALANCE_THRESHOLD = 0.01

DATA_DIRS = [
    MB_ROOT / "matrix_bt" / "data",
    MB_ROOT / "data",
    MB_ROOT / "backtesting refined" / "data",
]

BEAR_SET_A = ["TECS", "SQQQ", "SOXS", "UVXY"]
BEAR_SET_B = ["TECS", "SQQQ", "SOXS"]
BULL_SET_A = ["TECL", "TQQQ", "SOXL", "SVXY"]
BULL_SET_B = ["TECL", "TQQQ", "SOXL"]
RANK_WINDOWS = [5, 10, 15]
NORMAL_HOLDINGS = ["QLD", "QID", "XLP", "SHY", "TYD", "SOXX", "TYO", "DBC", "DBO", "SHV", "XLE", "GLD", "UUP", "TLT", "IEF", "TMF"]
NORMAL_REFERENCES = ["SPY", "QQQ", "XLK", "BND"]

OUTPUT_DIR = ROOT / "serenity_side_backtest_outputs"
SECTOR_BY_TICKER = {
    "BND": "Bonds",
    "DBC": "Commodities",
    "DBO": "Oil",
    "GLD": "Gold",
    "IEF": "Treasuries",
    "QID": "Nasdaq 100",
    "QLD": "Nasdaq 100",
    "SHV": "Cash",
    "SHY": "Treasuries",
    "SOXX": "Semiconductors",
    "SOXL": "Semiconductors",
    "SVXY": "Volatility",
    "TECL": "Technology",
    "TLT": "Treasuries",
    "TMF": "Treasuries",
    "TQQQ": "Nasdaq 100",
    "TYD": "Treasuries",
    "TYO": "Treasuries",
    "UUP": "US Dollar",
    "VIXM": "Volatility",
    "XLE": "Energy",
    "XLP": "Consumer Staples",
}


@dataclass
class Trade:
    side: str
    ticker: str
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    entry_cost_dollar: float
    proceeds_dollar: float
    pnl_dollar: float
    pnl_pct: float


def fmt_pct(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}%"


def fmt_ratio(value: float, digits: int = 2) -> str:
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return f"{value:.{digits}f}"


def year_fraction(start: pd.Timestamp, end: pd.Timestamp) -> float:
    return max((end - start).days / 365.25, 1.0 / 365.25)


def load_price_df(ticker: str) -> pd.DataFrame:
    for data_dir in DATA_DIRS:
        path = data_dir / f"{ticker}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path, parse_dates=["Date"])
        if "Adj Close" in df.columns and "Adj_Close" not in df.columns:
            df = df.rename(columns={"Adj Close": "Adj_Close"})
        for col in ("Close", "Adj_Close", "High", "Volume"):
            if col not in df.columns:
                if col == "Adj_Close":
                    df[col] = df["Close"]
                elif col == "High":
                    df[col] = df["Close"]
                elif col == "Volume":
                    df[col] = 0.0
        df = (
            df[["Date", "Close", "Adj_Close", "High", "Volume"]]
            .dropna(subset=["Date", "Close", "Adj_Close"])
            .sort_values("Date")
            .reset_index(drop=True)
        )
        return df
    raise FileNotFoundError(f"Missing data for {ticker}")


def latest_available_date(ticker: str) -> pd.Timestamp:
    df = load_price_df(ticker)
    return pd.Timestamp(df["Date"].iloc[-1])


def common_end_date(tickers: list[str]) -> pd.Timestamp:
    return min(latest_available_date(ticker) for ticker in tickers)


def build_master_frame(tickers: list[str]) -> pd.DataFrame:
    merged: pd.DataFrame | None = None
    for ticker in tickers:
        df = load_price_df(ticker).rename(
            columns={
                "Close": f"{ticker}_Close",
                "Adj_Close": f"{ticker}_Adj_Close",
                "High": f"{ticker}_High",
                "Volume": f"{ticker}_Volume",
            }
        )
        cols = ["Date", f"{ticker}_Close", f"{ticker}_Adj_Close", f"{ticker}_High", f"{ticker}_Volume"]
        if merged is None:
            merged = df[cols].copy()
        else:
            merged = merged.merge(df[cols], on="Date", how="outer")
    assert merged is not None
    merged = merged.sort_values("Date").reset_index(drop=True)
    price_cols = [c for c in merged.columns if c.endswith(("_Close", "_Adj_Close", "_High"))]
    volume_cols = [c for c in merged.columns if c.endswith("_Volume")]
    merged[price_cols] = merged[price_cols].ffill()
    merged[volume_cols] = merged[volume_cols].fillna(0.0)
    end_date = common_end_date(tickers)
    merged = merged[(merged["Date"] >= START_DATE) & (merged["Date"] <= end_date)].reset_index(drop=True)
    return merged


def rolling_volatility(adj_close: pd.Series, window: int) -> pd.Series:
    returns = adj_close.pct_change()
    return returns.rolling(window, min_periods=window).std()


def cumulative_return(adj_close: pd.Series, window: int) -> pd.Series:
    return adj_close / adj_close.shift(window) - 1.0


def prepare_indicators(df: pd.DataFrame, tickers: list[str]) -> dict[str, pd.Series]:
    out: dict[str, pd.Series] = {}
    for ticker in tickers:
        adj = df[f"{ticker}_Adj_Close"].astype(float).reset_index(drop=True)
        close = df[f"{ticker}_Close"].astype(float).reset_index(drop=True)
        out[f"{ticker}_Adj_Close"] = adj
        out[f"{ticker}_Close"] = close

    for ticker in set(BEAR_SET_A + BULL_SET_A + ["TQQQ", "TECL", "UPRO", "UDOW"]):
        adj = out[f"{ticker}_Adj_Close"].to_numpy(dtype=float)
        out[f"{ticker}_RSI_10"] = pd.Series(calc_rsi_wilder(adj, 10))

    for ticker, window in [
        ("XLK", 10), ("XLK", 63), ("SOXX", 10), ("BND", 21),
        ("SPY", 60), ("DBC", 10), ("DBC", 60), ("TLT", 60),
        ("TLT", 126), ("TMF", 10),
    ]:
        adj = out[f"{ticker}_Adj_Close"].to_numpy(dtype=float)
        out[f"{ticker}_RSI_{window}"] = pd.Series(calc_rsi_wilder(adj, window))

    for ticker in set(BEAR_SET_A + BEAR_SET_B + BULL_SET_A + BULL_SET_B):
        adj = out[f"{ticker}_Adj_Close"]
        for window in RANK_WINDOWS:
            out[f"{ticker}_RSI_{window}"] = pd.Series(calc_rsi_wilder(adj.to_numpy(dtype=float), window))
            out[f"{ticker}_VOL_{window}"] = rolling_volatility(adj, window)
            out[f"{ticker}_CRETURN_{window}"] = cumulative_return(adj, window)

    for ticker, window in [("SPY", 8), ("QQQ", 3), ("DBC", 9), ("XLE", 30), ("UUP", 50)]:
        close = out[f"{ticker}_Close"].to_numpy(dtype=float)
        out[f"{ticker}_EMA_{window}"] = pd.Series(calc_ema(close, window))

    for ticker, window in [("DBC", 50), ("DBC", 100), ("GLD", 60), ("GLD", 200), ("TLT", 350), ("IEF", 200)]:
        close = out[f"{ticker}_Close"].to_numpy(dtype=float)
        out[f"{ticker}_SMA_{window}"] = pd.Series(calc_sma(close, window))

    return out


def pick_one(indicators: dict[str, pd.Series], tickers: list[str], field: str, window: int, idx: int, bottom: bool) -> str | None:
    vals: dict[str, float] = {}
    for ticker in tickers:
        value = indicators[f"{ticker}_{field}_{window}"].iloc[idx]
        if pd.notna(value):
            vals[ticker] = float(value)
    if not vals:
        return None
    return min(vals, key=vals.get) if bottom else max(vals, key=vals.get)


def filtered_blend(indicators: dict[str, pd.Series], ticker_sets_with_bottom: list[tuple[list[str], bool]], idx: int) -> dict[str, float]:
    votes: dict[str, float] = {}
    n_sets = len(ticker_sets_with_bottom)
    nodes_per_set = len(RANK_WINDOWS) * 3
    for tickers, bottom in ticker_sets_with_bottom:
        for window in RANK_WINDOWS:
            for field in ("VOL", "CRETURN", "RSI"):
                winner = pick_one(indicators, tickers, field, window, idx, bottom)
                if winner is not None:
                    votes[winner] = votes.get(winner, 0.0) + (1.0 / (n_sets * nodes_per_set))
    total = sum(votes.values())
    if total <= 0.0:
        return {}
    return {ticker: weight / total for ticker, weight in votes.items()}


def bear_blend(indicators: dict[str, pd.Series], idx: int) -> dict[str, float]:
    return filtered_blend(indicators, [(BEAR_SET_A, False), (BEAR_SET_B, False)], idx)


def bull_blend(indicators: dict[str, pd.Series], idx: int) -> dict[str, float]:
    return filtered_blend(indicators, [(BULL_SET_A, True), (BULL_SET_B, True)], idx)


def bear_blend_no_vix(indicators: dict[str, pd.Series], idx: int) -> dict[str, float]:
    return filtered_blend(indicators, [(BEAR_SET_B, False)], idx)


def bull_blend_no_vix(indicators: dict[str, pd.Series], idx: int) -> dict[str, float]:
    return filtered_blend(indicators, [(BULL_SET_B, True)], idx)


def uvxy_only_blend() -> dict[str, float]:
    return {"UVXY": 1.0}


def scale_and_add_bnd(weights: dict[str, float], risky_scale: float, bnd_weight: float) -> dict[str, float]:
    result = {ticker: weight * risky_scale for ticker, weight in weights.items()}
    if bnd_weight > 0.0:
        result["BND"] = result.get("BND", 0.0) + bnd_weight
    total = sum(result.values())
    return {ticker: weight / total for ticker, weight in result.items()} if total > 0 else {}


def above_ema(indicators: dict[str, pd.Series], ticker: str, window: int, idx: int) -> bool:
    close = indicators[f"{ticker}_Close"].iloc[idx]
    ema = indicators[f"{ticker}_EMA_{window}"].iloc[idx]
    return bool(pd.notna(close) and pd.notna(ema) and float(close) > float(ema))


def above_sma(indicators: dict[str, pd.Series], ticker: str, window: int, idx: int) -> bool:
    close = indicators[f"{ticker}_Close"].iloc[idx]
    sma = indicators[f"{ticker}_SMA_{window}"].iloc[idx]
    return bool(pd.notna(close) and pd.notna(sma) and float(close) > float(sma))


def rsi_val(indicators: dict[str, pd.Series], ticker: str, window: int, idx: int, default: float = 50.0) -> float:
    value = indicators[f"{ticker}_RSI_{window}"].iloc[idx]
    return default if pd.isna(value) else float(value)


def normal_slot(indicators: dict[str, pd.Series], idx: int, slot: int) -> str | dict[str, float]:
    xlk10 = rsi_val(indicators, "XLK", 10, idx)
    xlk63 = rsi_val(indicators, "XLK", 63, idx)

    if slot == 0:
        if xlk10 < 29:
            return "QLD"
        if xlk10 > 80:
            return "QID"
        if above_ema(indicators, "SPY", 8, idx):
            return "SHY" if rsi_val(indicators, "SPY", 60, idx) > 60 else "QLD"
        return "QLD" if above_ema(indicators, "QQQ", 3, idx) else "XLP"

    if slot == 1:
        if xlk10 < 29:
            return "QLD"
        if xlk10 > 80:
            return "QID"
        return "QLD" if xlk63 > 50 else "TYD"

    if slot == 2:
        soxx10 = rsi_val(indicators, "SOXX", 10, idx)
        if soxx10 < 30:
            return "SOXX"
        if xlk10 < 29:
            return "QLD"
        if xlk10 > 80:
            return "QID"
        return "QLD" if xlk63 > 50 else "TYD"

    if slot == 3:
        if xlk10 < 29:
            return "QLD"
        if xlk10 > 80:
            return "QID"
        return "TYO" if rsi_val(indicators, "BND", 21, idx) < 50 else "QLD"

    if slot == 4:
        return {"DBC": 0.6, "DBO": 0.4} if above_ema(indicators, "DBC", 9, idx) else "SHV"

    if slot == 5:
        return "XLE" if above_ema(indicators, "XLE", 30, idx) else "SHV"

    if slot == 6:
        dbc10 = rsi_val(indicators, "DBC", 10, idx)
        if dbc10 < 17:
            return "DBC"
        if above_sma(indicators, "DBC", 100, idx):
            if above_sma(indicators, "DBC", 50, idx):
                return "SHV" if rsi_val(indicators, "DBC", 60, idx) > 60 else "DBC"
            return "SHV"
        return "SHV"

    if slot == 7:
        if above_sma(indicators, "GLD", 200, idx):
            return "GLD" if above_sma(indicators, "GLD", 60, idx) else "SHV"
        return "SHV"

    if slot == 8:
        return "UUP" if above_ema(indicators, "UUP", 50, idx) else "XLP"

    if slot == 9:
        tlt60 = rsi_val(indicators, "TLT", 60, idx)
        if above_sma(indicators, "TLT", 350, idx):
            return "SHY" if tlt60 > 62 else "TLT"
        return "TLT" if tlt60 > 53 else "SHY"

    if slot == 10:
        return "IEF" if above_sma(indicators, "IEF", 200, idx) else "XLP"

    if slot == 11:
        tmf10 = rsi_val(indicators, "TMF", 10, idx)
        if tmf10 < 32:
            return "TMF"
        return "TYD" if rsi_val(indicators, "TLT", 126, idx) > 50 else "TYO"

    return "SHV"


def normal_portfolio(indicators: dict[str, pd.Series], idx: int) -> dict[str, float]:
    weights: dict[str, float] = {}
    slot_weight = 1.0 / 12.0
    for slot in range(12):
        result = normal_slot(indicators, idx, slot)
        if isinstance(result, dict):
            for ticker, weight in result.items():
                weights[ticker] = weights.get(ticker, 0.0) + slot_weight * weight
        else:
            weights[result] = weights.get(result, 0.0) + slot_weight
    total = sum(weights.values())
    return {ticker: weight / total for ticker, weight in weights.items()} if total > 0 else {}


def compute_target(side: str, indicators: dict[str, pd.Series], idx: int) -> dict[str, float]:
    tqqq = indicators["TQQQ_RSI_10"].iloc[idx]
    tecl = indicators["TECL_RSI_10"].iloc[idx]
    upro = indicators["UPRO_RSI_10"].iloc[idx]
    udow = indicators["UDOW_RSI_10"].iloc[idx]

    if pd.isna(tqqq) or pd.isna(tecl) or pd.isna(upro) or pd.isna(udow):
        return {}

    if side == "short_only":
        if tqqq > 82:
            return bear_blend(indicators, idx)
        if tecl > 80:
            return scale_and_add_bnd(bear_blend(indicators, idx), 0.66, 0.34)
        if upro > 78:
            return scale_and_add_bnd(bear_blend(indicators, idx), 0.33, 0.67)
        return {}

    if side == "short_no_vix":
        if tqqq > 82:
            return bear_blend_no_vix(indicators, idx)
        if tecl > 80:
            return scale_and_add_bnd(bear_blend_no_vix(indicators, idx), 0.66, 0.34)
        if upro > 78:
            return scale_and_add_bnd(bear_blend_no_vix(indicators, idx), 0.33, 0.67)
        return {}

    if side == "uvxy_only":
        if tqqq > 82:
            return uvxy_only_blend()
        if tecl > 80:
            return scale_and_add_bnd(uvxy_only_blend(), 0.66, 0.34)
        if upro > 78:
            return scale_and_add_bnd(uvxy_only_blend(), 0.33, 0.67)
        return {}

    if side == "long_only":
        if tqqq < 28:
            return bull_blend(indicators, idx)
        if tecl < 29:
            return scale_and_add_bnd(bull_blend(indicators, idx), 0.75, 0.25)
        if udow < 24:
            return scale_and_add_bnd(bull_blend(indicators, idx), 0.50, 0.50)
        if upro < 26:
            return scale_and_add_bnd(bull_blend(indicators, idx), 0.25, 0.75)
        return {}

    if side == "long_no_vix":
        if tqqq < 28:
            return bull_blend_no_vix(indicators, idx)
        if tecl < 29:
            return scale_and_add_bnd(bull_blend_no_vix(indicators, idx), 0.75, 0.25)
        if udow < 24:
            return scale_and_add_bnd(bull_blend_no_vix(indicators, idx), 0.50, 0.50)
        if upro < 26:
            return scale_and_add_bnd(bull_blend_no_vix(indicators, idx), 0.25, 0.75)
        return {}

    if side == "normal_only":
        return normal_portfolio(indicators, idx)

    raise ValueError(f"Unsupported side: {side}")


def target_diff(current_weights: dict[str, float], target: dict[str, float]) -> float:
    tickers = set(current_weights) | set(target)
    if not tickers:
        return 0.0
    return max(abs(current_weights.get(t, 0.0) - target.get(t, 0.0)) for t in tickers)


def compute_yearly_aggregates(
    dates: pd.DatetimeIndex,
    equity: np.ndarray,
    invested: np.ndarray,
) -> tuple[float, float]:
    years = pd.Index(dates.year).unique()
    timar_rows: list[float] = []
    for year in years:
        mask = dates.year == year
        if mask.sum() == 0:
            continue
        year_eq = equity[mask]
        year_inv = invested[mask]
        start_val = float(year_eq[0])
        end_val = float(year_eq[-1])
        frac = year_fraction(dates[mask][0], dates[mask][-1])
        cagr = ((end_val / start_val) ** (1.0 / frac) - 1.0) * 100.0 if start_val > 0 and end_val > 0 else -100.0
        peaks = np.maximum.accumulate(year_eq)
        dd = np.where(peaks > 0.0, year_eq / peaks - 1.0, 0.0)
        max_dd_pct = abs(float(dd.min())) * 100.0
        tim_pct = float(year_inv.mean()) * 100.0
        timar = cagr / (tim_pct / 100.0) if tim_pct > 0 else 0.0
        _ = max_dd_pct
        timar_rows.append(timar)
    if not timar_rows:
        return 0.0, 0.0
    return float(np.mean(timar_rows)), float(np.median(timar_rows))


def compute_summary_metrics(
    equity: pd.Series,
    invested_pct: pd.Series,
    trades_df: pd.DataFrame,
    initial_capital: float,
) -> dict[str, object]:
    years = max(len(equity.index) / 252.0, 1.0 / 252.0)
    end_equity = float(equity.iloc[-1])
    total_profit_pct = ((end_equity - initial_capital) / initial_capital) * 100.0 if initial_capital > 0 else 0.0
    cagr = ((end_equity / initial_capital) ** (1.0 / years) - 1.0) * 100.0 if initial_capital > 0 and end_equity > 0 else -100.0
    dd = equity / equity.cummax() - 1.0
    max_dd_pct = abs(float(dd.min())) * 100.0 if len(dd) else 0.0
    tim_pct = float(invested_pct.mean()) if len(invested_pct) else 0.0
    timar = cagr / (tim_pct / 100.0) if tim_pct > 0.0 else 0.0
    timar1 = timar / max_dd_pct if max_dd_pct > 0.0 else (float("inf") if timar > 0.0 else 0.0)
    rtdd = cagr / max_dd_pct if max_dd_pct > 0.0 else (float("inf") if cagr > 0.0 else 0.0)
    avg_timar, median_timar = compute_yearly_aggregates(
        pd.DatetimeIndex(equity.index),
        equity.to_numpy(dtype=float),
        (invested_pct.to_numpy(dtype=float) > 0.0).astype(float),
    )

    total_trades = len(trades_df)
    avg_trades_per_month = total_trades / (years * 12.0) if years > 0.0 else 0.0
    avg_trades_per_day = total_trades / max(len(equity.index), 1)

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
        "Period Start": str(equity.index[0].date()),
        "Period End": str(equity.index[-1].date()),
        "Profit %": f"{total_profit_pct:.1f}%",
        "TIMAR1": fmt_ratio(timar1, 2),
        "Max Drawdown %": fmt_pct(max_dd_pct, 1),
        "Time In Market %": fmt_pct(tim_pct, 1),
        "AVG TIMAR % / Year": fmt_pct(avg_timar, 1),
        "IS TIMAR (IS all Time)": fmt_pct(timar, 1),
        "Median TIMAR per Year": fmt_pct(median_timar, 1),
        "Total Trades": total_trades,
        "AVG Trades Per Month": round(avg_trades_per_month, 2),
        "Avg Trades Per Day": round(avg_trades_per_day, 3),
        "CAGR %": fmt_pct(cagr, 1),
        "Win %": fmt_pct(win_pct, 1),
        "AVG P&L %": fmt_pct(avg_pnl_pct, 2),
        "Return / Drawdown (CALMAR)": fmt_ratio(rtdd, 2),
        "Reward to Risk Ratio": fmt_ratio(reward_to_risk, 2),
        "Average Profit Per Trade %": fmt_pct(avg_profit_per_trade_pct, 2),
        "Avg Winning Trade %": fmt_pct(avg_winning_trade_pct, 2),
    }


def summarize_equity_slice(
    equity_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    side: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    row_type: str,
) -> pd.DataFrame:
    if equity_df.empty:
        return pd.DataFrame()
    indexed = equity_df.copy()
    indexed["Date"] = pd.to_datetime(indexed["Date"])
    indexed = indexed.set_index("Date").sort_index()
    period_slice = indexed[(indexed.index >= start) & (indexed.index <= end)].copy()
    if period_slice.empty:
        return pd.DataFrame()
    if trades_df.empty:
        period_trades = pd.DataFrame()
    else:
        exits = pd.to_datetime(trades_df["exit_date"])
        period_trades = trades_df[(exits >= period_slice.index[0]) & (exits <= period_slice.index[-1])].copy()
    summary = compute_summary_metrics(
        period_slice["Equity"],
        period_slice["InvestedPct"],
        period_trades,
        float(period_slice["Equity"].iloc[0]),
    )
    summary["System"] = side
    summary["Side"] = side
    summary["RowType"] = row_type
    return pd.DataFrame([summary])


def close_position(
    side: str,
    ticker: str,
    state: dict[str, object],
    date: pd.Timestamp,
    close_price: float,
    slippage_rate: float,
) -> tuple[float, Trade]:
    shares = float(state["shares"])
    proceeds = shares * close_price * (1.0 - slippage_rate)
    entry_cost = float(state["entry_cost_dollar"])
    pnl_dollar = proceeds - entry_cost
    pnl_pct = (pnl_dollar / entry_cost * 100.0) if entry_cost > 0 else 0.0
    trade = Trade(
        side=side,
        ticker=ticker,
        entry_date=pd.Timestamp(state["entry_date"]),
        exit_date=date,
        entry_cost_dollar=round(entry_cost, 2),
        proceeds_dollar=round(proceeds, 2),
        pnl_dollar=round(pnl_dollar, 2),
        pnl_pct=round(pnl_pct, 4),
    )
    return proceeds, trade


def run_side_backtest(side: str, master: pd.DataFrame, indicators: dict[str, pd.Series]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    slippage_rate = SLIPPAGE_BPS / 10_000.0
    cash = INITIAL_CAPITAL
    holdings: dict[str, dict[str, object]] = {}
    equity_rows: list[dict[str, object]] = []
    trades: list[Trade] = []

    for idx, row in master.iterrows():
        date = pd.Timestamp(row["Date"])

        holdings_value = 0.0
        current_weights: dict[str, float] = {}
        for ticker, state in holdings.items():
            close_price = float(row[f"{ticker}_Close"])
            market_value = float(state["shares"]) * close_price
            state["market_value"] = market_value
            holdings_value += market_value

        portfolio_value = cash + holdings_value
        if portfolio_value <= 0:
            portfolio_value = 0.0

        if portfolio_value > 0.0:
            for ticker, state in holdings.items():
                current_weights[ticker] = float(state["market_value"]) / portfolio_value

        target = compute_target(side, indicators, idx)

        if target_diff(current_weights, target) >= REBALANCE_THRESHOLD:
            new_trades: list[Trade] = []
            for ticker, state in list(holdings.items()):
                proceeds, trade = close_position(side, ticker, state, date, float(row[f"{ticker}_Close"]), slippage_rate)
                cash += proceeds
                new_trades.append(trade)
            holdings = {}

            rebalance_value = cash
            for ticker, weight in target.items():
                close_price = float(row[f"{ticker}_Close"])
                if close_price <= 0.0 or weight <= 0.0:
                    continue
                gross_alloc = rebalance_value * weight
                shares = gross_alloc / (close_price * (1.0 + slippage_rate))
                entry_cost = shares * close_price * (1.0 + slippage_rate)
                cash -= entry_cost
                holdings[ticker] = {
                    "shares": shares,
                    "entry_date": date,
                    "entry_cost_dollar": entry_cost,
                }
            trades.extend(new_trades)

            holdings_value = 0.0
            for ticker, state in holdings.items():
                close_price = float(row[f"{ticker}_Close"])
                market_value = float(state["shares"]) * close_price
                state["market_value"] = market_value
                holdings_value += market_value
            portfolio_value = cash + holdings_value

        invested_pct = (holdings_value / portfolio_value * 100.0) if portfolio_value > 0 else 0.0
        equity_rows.append(
            {
                "Date": date,
                "Equity": portfolio_value,
                "InvestedPct": invested_pct,
                "ActiveCount": len(holdings),
            }
        )

    if equity_rows and holdings:
        last_row = master.iloc[-1]
        last_date = pd.Timestamp(last_row["Date"])
        final_equity = float(equity_rows[-1]["Equity"])
        for ticker, state in list(holdings.items()):
            proceeds, trade = close_position(side, ticker, state, last_date, float(last_row[f"{ticker}_Close"]), slippage_rate)
            final_equity += proceeds - float(state["market_value"])
            trades.append(trade)
        equity_rows[-1]["Equity"] = final_equity

    equity_df = pd.DataFrame(equity_rows)
    trades_df = pd.DataFrame([t.__dict__ for t in trades])

    full_summary = compute_summary_metrics(
        equity_df.set_index("Date")["Equity"],
        equity_df.set_index("Date")["InvestedPct"],
        trades_df,
        INITIAL_CAPITAL,
    )
    full_summary["System"] = side
    full_summary["Side"] = side
    full_summary_df = pd.DataFrame([full_summary])

    yearly_rows: list[dict[str, object]] = []
    if not equity_df.empty:
        indexed_equity = equity_df.set_index("Date")
        for year, year_slice in indexed_equity.groupby(indexed_equity.index.year):
            year_trades = trades_df[pd.to_datetime(trades_df["exit_date"]).dt.year == year].copy() if not trades_df.empty else pd.DataFrame()
            summary = compute_summary_metrics(
                year_slice["Equity"],
                year_slice["InvestedPct"],
                year_trades,
                float(year_slice["Equity"].iloc[0]),
            )
            summary["System"] = side
            summary["Side"] = side
            summary["Year"] = int(year)
            yearly_rows.append(summary)
    yearly_df = pd.DataFrame(yearly_rows)
    if not equity_df.empty:
        equity_df = equity_df.copy()
        equity_df["Side"] = side
    return full_summary_df, yearly_df, equity_df, trades_df


def compute_period_summaries(
    equity_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    side: str,
    freq: str,
) -> pd.DataFrame:
    if equity_df.empty:
        return pd.DataFrame()
    indexed = equity_df.copy()
    indexed["Date"] = pd.to_datetime(indexed["Date"])
    indexed = indexed.set_index("Date").sort_index()
    rows: list[dict[str, object]] = []
    for period, period_slice in indexed.groupby(pd.Grouper(freq=freq)):
        if period_slice.empty:
            continue
        start_equity = float(period_slice["Equity"].iloc[0])
        end_equity = float(period_slice["Equity"].iloc[-1])
        profit_pct = ((end_equity - start_equity) / start_equity * 100.0) if start_equity > 0 else 0.0
        years = year_fraction(period_slice.index[0], period_slice.index[-1])
        cagr = ((end_equity / start_equity) ** (1.0 / years) - 1.0) * 100.0 if start_equity > 0 and end_equity > 0 else -100.0
        dd = period_slice["Equity"] / period_slice["Equity"].cummax() - 1.0
        max_dd_pct = abs(float(dd.min())) * 100.0 if len(dd) else 0.0
        tim_pct = float(period_slice["InvestedPct"].mean()) if len(period_slice) else 0.0
        time_in_cash_pct = 100.0 - tim_pct
        timar = cagr / (tim_pct / 100.0) if tim_pct > 0.0 else 0.0
        timar1 = timar / max_dd_pct if max_dd_pct > 0.0 else (float("inf") if timar > 0.0 else 0.0)
        rtdd = cagr / max_dd_pct if max_dd_pct > 0.0 else (float("inf") if cagr > 0.0 else 0.0)
        if trades_df.empty:
            period_trades = pd.DataFrame()
        else:
            exits = pd.to_datetime(trades_df["exit_date"])
            period_trades = trades_df[(exits >= period_slice.index[0]) & (exits <= period_slice.index[-1])].copy()
        total_trades = len(period_trades)
        avg_trades_per_month = total_trades / max(((period_slice.index[-1] - period_slice.index[0]).days / 30.4375), 1.0)
        avg_trades_per_day = total_trades / max(len(period_slice), 1)
        if period_trades.empty:
            win_pct = avg_pnl_pct = reward_to_risk = avg_profit_per_trade_pct = avg_winning_trade_pct = ""
        else:
            wins = period_trades[period_trades["pnl_pct"] > 0.0]
            losses = period_trades[period_trades["pnl_pct"] <= 0.0]
            win_pct_num = float((period_trades["pnl_pct"] > 0.0).mean()) * 100.0
            avg_pnl_num = float(period_trades["pnl_pct"].mean())
            avg_profit_per_trade_num = avg_pnl_num
            avg_winning_trade_num = float(wins["pnl_pct"].mean()) if not wins.empty else 0.0
            avg_win_dollar = float(wins["pnl_dollar"].mean()) if not wins.empty else 0.0
            avg_loss_dollar = abs(float(losses["pnl_dollar"].mean())) if not losses.empty else 0.0
            reward_to_risk_num = avg_win_dollar / avg_loss_dollar if avg_loss_dollar > 0.0 else 0.0
            win_pct = fmt_pct(win_pct_num, 0)
            avg_pnl_pct = fmt_pct(avg_pnl_num, 1)
            reward_to_risk = fmt_ratio(reward_to_risk_num, 1)
            avg_profit_per_trade_pct = fmt_pct(avg_profit_per_trade_num, 1)
            avg_winning_trade_pct = fmt_pct(avg_winning_trade_num, 1)
        rows.append(
            {
                "Side": side,
                "Period Start": str(period_slice.index[0].date()),
                "Period End": str(period_slice.index[-1].date()),
                "Profit %": fmt_pct(profit_pct, 1),
                "TIMAR1": fmt_ratio(timar1, 1),
                "Max Drawdown %": fmt_pct(max_dd_pct, 1),
                "Time In Market %": fmt_pct(tim_pct, 1),
                "Time In Cash%": fmt_pct(time_in_cash_pct, 1),
                "TIMAR%": fmt_pct(timar, 1),
                "Total Trades": total_trades,
                "AVG Trades Per Month": round(avg_trades_per_month, 1),
                "Avg Trades Per Day": round(avg_trades_per_day, 1),
                "CAGR %": fmt_pct(cagr, 1),
                "CAGR % Projection": fmt_pct((cagr / (tim_pct / 100.0)) if tim_pct > 0 else 0.0, 1),
                "Return $": f"${(profit_pct / 100.0) * INITIAL_CAPITAL:,.0f}" if profit_pct >= 0 else f"-${abs((profit_pct / 100.0) * INITIAL_CAPITAL):,.0f}",
                "Win %": win_pct,
                "AVG P&L %": avg_pnl_pct,
                "Return / Drawdown (CALMAR)": fmt_ratio(rtdd, 1),
                "Reward to Risk Ratio": reward_to_risk,
                "Average Profit Per Trade %": avg_profit_per_trade_pct,
                "Avg Winning Trade %": avg_winning_trade_pct,
                "Year": int(period_slice.index[0].year),
                "Month": int(period_slice.index[0].month),
            }
        )
    return pd.DataFrame(rows)


def build_block_csv(full_out: pd.DataFrame, yearly_out: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "Label",
        "Period Start",
        "Period End",
        "Profit %",
        "TIMAR1",
        "Max Drawdown %",
        "Time In Market %",
        "AVG TIMAR % / Year",
        "IS TIMAR (IS all Time)",
        "Median TIMAR per Year",
        "Total Trades",
        "AVG Trades Per Month",
        "Avg Trades Per Day",
        "CAGR %",
        "Win %",
        "AVG P&L %",
        "Return / Drawdown (CALMAR)",
        "Reward to Risk Ratio",
        "Average Profit Per Trade %",
        "Avg Winning Trade %",
    ]
    rows: list[dict[str, object]] = []
    for side in ("long_only", "short_only", "long_no_vix", "short_no_vix", "uvxy_only", "normal_only"):
        block_title = "LONG" if side == "long_only" else "SHORT"
        if side == "long_no_vix":
            block_title = "LONG NO VIX"
        elif side == "short_no_vix":
            block_title = "SHORT NO VIX"
        elif side == "uvxy_only":
            block_title = "UVXY ONLY"
        elif side == "normal_only":
            block_title = "NORMAL ONLY"
        rows.append({"Label": block_title})
        total_row = full_out[full_out["System"] == side].iloc[0].to_dict()
        total_row["Label"] = f"{block_title} TOTAL"
        rows.append({col: total_row.get(col, "") for col in metric_cols})

        side_years = yearly_out[yearly_out["System"] == side].sort_values("Year")
        for _, year_row in side_years.iterrows():
            data = year_row.to_dict()
            data["Label"] = str(int(year_row["Year"]))
            rows.append({col: data.get(col, "") for col in metric_cols})
        rows.append({"Label": ""})
    return pd.DataFrame(rows, columns=metric_cols)


def _parse_pct(value: object) -> float:
    text = str(value).strip().replace("%", "")
    if text == "" or text.lower() == "nan":
        return 0.0
    return float(text)


def _parse_num(value: object) -> float:
    text = str(value).strip()
    if text == "" or text.lower() == "nan":
        return 0.0
    return float(text)


def _parse_intlike(value: object) -> int:
    text = str(value).strip()
    if text == "" or text.lower() == "nan":
        return 0
    return int(float(text))


def benchmark_slice_metrics(benchmark_df: pd.DataFrame, start: object, end: object) -> tuple[str, str]:
    if benchmark_df.empty:
        return "", ""
    start_ts = pd.to_datetime(start)
    end_ts = pd.to_datetime(end)
    part = benchmark_df[(benchmark_df["Date"] >= start_ts) & (benchmark_df["Date"] <= end_ts)].copy()
    if part.empty:
        return "", ""
    curve = part["Adj_Close"].astype(float).reset_index(drop=True)
    start_val = float(curve.iloc[0])
    end_val = float(curve.iloc[-1])
    profit_pct = ((end_val / start_val) - 1.0) * 100.0 if start_val > 0 else 0.0
    dd = curve / curve.cummax() - 1.0
    max_dd_pct = abs(float(dd.min())) * 100.0 if len(dd) else 0.0
    return fmt_pct(profit_pct, 1), fmt_pct(max_dd_pct, 1)


def add_benchmark_columns(rows_df: pd.DataFrame, benchmark_df: pd.DataFrame, prefix: str = "SPY") -> pd.DataFrame:
    if rows_df.empty:
        return rows_df.copy()
    out = rows_df.copy()
    profits: list[str] = []
    dds: list[str] = []
    for _, row in out.iterrows():
        profit, max_dd = benchmark_slice_metrics(benchmark_df, row.get("Period Start", ""), row.get("Period End", ""))
        profits.append(profit)
        dds.append(max_dd)
    out[f"{prefix} Profit %"] = profits
    out[f"{prefix} Max Drawdown %"] = dds
    return out


def build_layout_csv(full_df: pd.DataFrame, yearly_df: pd.DataFrame, title: str, extra_top_rows: pd.DataFrame | None = None) -> pd.DataFrame:
    columns = [
        "Section",
        "Period",
        "Period Start",
        "Period End",
        "Profit %",
        "TIMAR1",
        "Max Drawdown %",
        "Time In Market %",
        "Time In Cash%",
        "TIMAR%",
        "Total Trades",
        "AVG Trades Per Month",
        "Avg Trades Per Day",
        "CAGR %",
        "CAGR % Projection",
        "Return $",
        "Win %",
        "AVG P&L %",
        "Return / Drawdown (CALMAR)",
        "Reward to Risk Ratio",
        "Average Profit Per Trade %",
        "Avg Winning Trade %",
        "SPY Profit %",
        "SPY Max Drawdown %",
    ]

    def convert_row(row: pd.Series, section: str, period: str) -> dict[str, object]:
        profit_pct = _parse_pct(row.get("Profit %", "0%"))
        tim_pct = _parse_pct(row.get("Time In Market %", "0%"))
        cagr_pct = _parse_pct(row.get("CAGR %", "0%"))
        projection = cagr_pct / (tim_pct / 100.0) if tim_pct > 0 else 0.0
        return {
            "Section": section,
            "Period": period,
            "Period Start": _fmt_date_short(row.get("Period Start", "")) if str(row.get("Period Start", "")).strip() else "",
            "Period End": _fmt_date_short(row.get("Period End", "")) if str(row.get("Period End", "")).strip() else "",
            "Profit %": row.get("Profit %", ""),
            "TIMAR1": str(row.get("TIMAR1", "")),
            "Max Drawdown %": row.get("Max Drawdown %", ""),
            "Time In Market %": row.get("Time In Market %", ""),
            "Time In Cash%": row.get("Time In Cash%", fmt_pct(100.0 - tim_pct, 1)),
            "TIMAR%": row.get("TIMAR%", row.get("IS TIMAR (IS all Time)", "")),
            "Total Trades": _parse_intlike(row.get("Total Trades", 0)),
            "AVG Trades Per Month": _parse_num(row.get("AVG Trades Per Month", 0)),
            "Avg Trades Per Day": _parse_num(row.get("Avg Trades Per Day", 0)),
            "CAGR %": row.get("CAGR %", ""),
            "CAGR % Projection": f"{projection:.1f}%",
            "Return $": f"${profit_pct * 1000:,.0f}",
            "Win %": row.get("Win %", ""),
            "AVG P&L %": row.get("AVG P&L %", ""),
            "Return / Drawdown (CALMAR)": row.get("Return / Drawdown (CALMAR)", ""),
            "Reward to Risk Ratio": row.get("Reward to Risk Ratio", ""),
            "Average Profit Per Trade %": row.get("Average Profit Per Trade %", ""),
            "Avg Winning Trade %": row.get("Avg Winning Trade %", ""),
            "SPY Profit %": row.get("SPY Profit %", ""),
            "SPY Max Drawdown %": row.get("SPY Max Drawdown %", ""),
        }

    rows: list[dict[str, object]] = []
    rows.append(convert_row(full_df.iloc[0], title, "Full Period"))
    if extra_top_rows is not None and not extra_top_rows.empty:
        for _, row in extra_top_rows.iterrows():
            rows.append(convert_row(row, "", str(row.get("RowType", "")).upper()))
    rows.append({"Section": "", "Period": "Year By Year"})

    for _, row in yearly_df.sort_values("Year", ascending=False).iterrows():
        rows.append(convert_row(row, "", str(int(row["Year"]))))

    return pd.DataFrame(rows, columns=columns)


def _fmt_date_short(value: object) -> str:
    ts = pd.to_datetime(value)
    return f"{ts.month}-{ts.day}-{str(ts.year)[2:]}"


def _fmt_pct0(value: object) -> str:
    num = _parse_pct(value)
    return f"{num:.0f}%"


def _fmt_num(value: object, digits: int = 1) -> str:
    text = str(value).strip()
    if text == "" or text.lower() == "nan":
        return ""
    try:
        num = float(text)
    except ValueError:
        return text
    return f"{num:.{digits}f}"


def _sector_for_ticker(ticker: object) -> str:
    return SECTOR_BY_TICKER.get(str(ticker).strip().upper(), "")


def _load_trade_price_cache(tickers: list[str]) -> dict[str, pd.Series]:
    cache: dict[str, pd.Series] = {}
    for ticker in sorted(set(str(t).strip().upper() for t in tickers if str(t).strip())):
        df = load_price_df(ticker)
        price_col = "Adj_Close" if "Adj_Close" in df.columns else "Close"
        cache[ticker] = (
            df[["Date", price_col]]
            .dropna(subset=["Date", price_col])
            .assign(Date=lambda x: pd.to_datetime(x["Date"]))
            .set_index("Date")[price_col]
            .astype(float)
            .sort_index()
        )
    return cache


def _compute_trade_max_dd_pct(trade: pd.Series, price_cache: dict[str, pd.Series]) -> str:
    ticker = str(trade.get("ticker", "")).strip().upper()
    prices = price_cache.get(ticker)
    if prices is None or prices.empty:
        return ""
    entry = pd.to_datetime(trade.get("entry_date"))
    exit_ = pd.to_datetime(trade.get("exit_date"))
    path = prices[(prices.index >= entry) & (prices.index <= exit_)].copy()
    if path.empty:
        return ""
    dd = (path / path.cummax() - 1.0) * 100.0
    return f"{abs(float(dd.min())):.2f}%"


def _build_preserved_trade_rows(
    trades_df: pd.DataFrame,
    month_start: pd.Timestamp,
    month_end: pd.Timestamp,
    price_cache: dict[str, pd.Series],
) -> list[list[str]]:
    if trades_df.empty:
        return []
    exits = pd.to_datetime(trades_df["exit_date"])
    period_trades = trades_df[(exits >= month_start) & (exits <= month_end)].copy()
    if period_trades.empty:
        return []

    period_trades["entry_date"] = pd.to_datetime(period_trades["entry_date"])
    period_trades["exit_date"] = pd.to_datetime(period_trades["exit_date"])
    period_trades = period_trades.sort_values(["exit_date", "entry_date", "ticker"], kind="stable")

    rows: list[list[str]] = []
    for _, trade in period_trades.iterrows():
        rows.append(
            [
                "",
                str(trade["ticker"]),
                _fmt_date_short(trade["entry_date"]),
                _sector_for_ticker(trade["ticker"]),
                _fmt_date_short(trade["exit_date"]),
                fmt_pct(float(trade["pnl_pct"]), 2),
                "",
                _compute_trade_max_dd_pct(trade, price_cache),
                "",
                "",
                "1",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
            ]
        )
    return rows


def build_preserved_layout_csv(
    full_df: pd.DataFrame,
    yearly_df: pd.DataFrame,
    monthly_df: pd.DataFrame,
    title: str,
    extra_top_rows: pd.DataFrame | None = None,
    trades_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    rows: list[list[str]] = []
    include_sector = trades_df is not None
    width = 25 if include_sector else 24
    trade_price_cache = _load_trade_price_cache(trades_df["ticker"].astype(str).tolist()) if include_sector and not trades_df.empty else {}

    rows.append([""] * 6 + [f"{title}"] + [""] * (width - 7))
    rows.append([""] * width)
    rows.append([""] * width)
    if include_sector:
        rows.append([
            "", "",
            "Period Start", "Sector", "Period End", "Profit %", "TIMAR1", "Max Drawdown %",
            "Time In Market %", "Time In Cash%", "TIMAR%", "Total Trades",
            "AVG Trades Per Month", "Avg Trades Per Day", "CAGR %",
            "CAGR % Projection", "Return $", "Win %", "AVG P&L %",
            "Return / Drawdown (CALMAR)", "Reward to Risk Ratio",
            "Average Profit Per Trade %", "Avg Winning Trade %",
            "SPY Profit %", "SPY Max Drawdown %",
        ])
    else:
        rows.append([
            "", "",
            "Period Start", "Period End", "Profit %", "TIMAR1", "Max Drawdown %",
            "Time In Market %", "Time In Cash%", "TIMAR%", "Total Trades",
            "AVG Trades Per Month", "Avg Trades Per Day", "CAGR %",
            "CAGR % Projection", "Return $", "Win %", "AVG P&L %",
            "Return / Drawdown (CALMAR)", "Reward to Risk Ratio",
            "Average Profit Per Trade %", "Avg Winning Trade %",
            "SPY Profit %", "SPY Max Drawdown %",
        ])

    def append_top_row(section: str, period: str, row: pd.Series) -> None:
        if include_sector:
            rows.append([
                section, period,
                _fmt_date_short(row["Period Start"]),
                "",
                _fmt_date_short(row["Period End"]),
                row["Profit %"],
                _fmt_num(row["TIMAR1"], 1),
                row["Max Drawdown %"],
                row["Time In Market %"],
                fmt_pct(100.0 - _parse_pct(row["Time In Market %"]), 1),
                row["IS TIMAR (IS all Time)"] if "IS TIMAR (IS all Time)" in row else row.get("TIMAR%", ""),
                str(_parse_intlike(row["Total Trades"])),
                str(int(round(float(row["AVG Trades Per Month"])))),
                f"{float(row['Avg Trades Per Day']):.1f}",
                row["CAGR %"],
                fmt_pct(_parse_pct(row["CAGR %"]) / (_parse_pct(row["Time In Market %"]) / 100.0) if _parse_pct(row["Time In Market %"]) > 0 else 0.0, 1),
                f"${_parse_pct(row['Profit %']) * 1000:,.0f}" if _parse_pct(row["Profit %"]) >= 0 else f"-${abs(_parse_pct(row['Profit %']) * 1000):,.0f}",
                _fmt_pct0(row["Win %"]),
                row["AVG P&L %"],
                _fmt_num(row["Return / Drawdown (CALMAR)"], 1),
                _fmt_num(row["Reward to Risk Ratio"], 1),
                row["Average Profit Per Trade %"],
                row["Avg Winning Trade %"],
                row.get("SPY Profit %", ""),
                row.get("SPY Max Drawdown %", ""),
            ])
        else:
            rows.append([
                section, period,
                _fmt_date_short(row["Period Start"]),
                _fmt_date_short(row["Period End"]),
                row["Profit %"],
                _fmt_num(row["TIMAR1"], 1),
                row["Max Drawdown %"],
                row["Time In Market %"],
                fmt_pct(100.0 - _parse_pct(row["Time In Market %"]), 1),
                row["IS TIMAR (IS all Time)"] if "IS TIMAR (IS all Time)" in row else row.get("TIMAR%", ""),
                str(_parse_intlike(row["Total Trades"])),
                str(int(round(float(row["AVG Trades Per Month"])))),
                f"{float(row['Avg Trades Per Day']):.1f}",
                row["CAGR %"],
                fmt_pct(_parse_pct(row["CAGR %"]) / (_parse_pct(row["Time In Market %"]) / 100.0) if _parse_pct(row["Time In Market %"]) > 0 else 0.0, 1),
                f"${_parse_pct(row['Profit %']) * 1000:,.0f}" if _parse_pct(row["Profit %"]) >= 0 else f"-${abs(_parse_pct(row['Profit %']) * 1000):,.0f}",
                _fmt_pct0(row["Win %"]),
                row["AVG P&L %"],
                _fmt_num(row["Return / Drawdown (CALMAR)"], 1),
                _fmt_num(row["Reward to Risk Ratio"], 1),
                row["Average Profit Per Trade %"],
                row["Avg Winning Trade %"],
                row.get("SPY Profit %", ""),
                row.get("SPY Max Drawdown %", ""),
            ])

    full = full_df.iloc[0]
    append_top_row(title, "Full Period", full)
    if extra_top_rows is not None and not extra_top_rows.empty:
        for _, row in extra_top_rows.iterrows():
            append_top_row("", str(row.get("RowType", "")).upper(), row)

    rows.append(["", "", "Year By Year"] + [""] * (width - 3))

    years = yearly_df.sort_values("Year", ascending=False)
    month_names = {
        1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
        7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
    }
    for _, year in years.iterrows():
        if include_sector:
            rows.append([
                "", str(int(year["Year"])),
                _fmt_date_short(year["Period Start"]),
                "",
                _fmt_date_short(year["Period End"]),
                year["Profit %"],
                _fmt_num(year["TIMAR1"], 1),
                year["Max Drawdown %"],
                year["Time In Market %"],
                fmt_pct(100.0 - _parse_pct(year["Time In Market %"]), 1),
                year["IS TIMAR (IS all Time)"] if "IS TIMAR (IS all Time)" in year else "",
                str(_parse_intlike(year["Total Trades"])),
                str(int(round(float(year["AVG Trades Per Month"])))),
                f"{float(year['Avg Trades Per Day']):.1f}",
                year["CAGR %"],
                fmt_pct(_parse_pct(year["CAGR %"]) / (_parse_pct(year["Time In Market %"]) / 100.0) if _parse_pct(year["Time In Market %"]) > 0 else 0.0, 1),
                f"${_parse_pct(year['Profit %']) * 1000:,.0f}" if _parse_pct(year["Profit %"]) >= 0 else f"-${abs(_parse_pct(year['Profit %']) * 1000):,.0f}",
                _fmt_pct0(year["Win %"]),
                year["AVG P&L %"],
                _fmt_num(year["Return / Drawdown (CALMAR)"], 1),
                _fmt_num(year["Reward to Risk Ratio"], 1),
                year["Average Profit Per Trade %"],
                year["Avg Winning Trade %"],
                year.get("SPY Profit %", ""),
                year.get("SPY Max Drawdown %", ""),
            ])
        else:
            rows.append([
                "", str(int(year["Year"])),
                _fmt_date_short(year["Period Start"]),
                _fmt_date_short(year["Period End"]),
                year["Profit %"],
                _fmt_num(year["TIMAR1"], 1),
                year["Max Drawdown %"],
                year["Time In Market %"],
                fmt_pct(100.0 - _parse_pct(year["Time In Market %"]), 1),
                year["IS TIMAR (IS all Time)"] if "IS TIMAR (IS all Time)" in year else "",
                str(_parse_intlike(year["Total Trades"])),
                str(int(round(float(year["AVG Trades Per Month"])))),
                f"{float(year['Avg Trades Per Day']):.1f}",
                year["CAGR %"],
                fmt_pct(_parse_pct(year["CAGR %"]) / (_parse_pct(year["Time In Market %"]) / 100.0) if _parse_pct(year["Time In Market %"]) > 0 else 0.0, 1),
                f"${_parse_pct(year['Profit %']) * 1000:,.0f}" if _parse_pct(year["Profit %"]) >= 0 else f"-${abs(_parse_pct(year['Profit %']) * 1000):,.0f}",
                _fmt_pct0(year["Win %"]),
                year["AVG P&L %"],
                _fmt_num(year["Return / Drawdown (CALMAR)"], 1),
                _fmt_num(year["Reward to Risk Ratio"], 1),
                year["Average Profit Per Trade %"],
                year["Avg Winning Trade %"],
                year.get("SPY Profit %", ""),
                year.get("SPY Max Drawdown %", ""),
            ])
        months = monthly_df[monthly_df["Year"] == int(year["Year"])].sort_values("Month", ascending=False)
        for _, month in months.iterrows():
            if include_sector:
                rows.append([
                    "", f"  {month_names[int(month['Month'])]}",
                    _fmt_date_short(month["Period Start"]),
                    "",
                    _fmt_date_short(month["Period End"]),
                    month["Profit %"],
                    _fmt_num(month["TIMAR1"], 1),
                    month["Max Drawdown %"],
                    month["Time In Market %"],
                    month["Time In Cash%"],
                    month["TIMAR%"],
                    str(_parse_intlike(month["Total Trades"])),
                    str(_parse_intlike(month["AVG Trades Per Month"])),
                    str(_parse_intlike(month["Avg Trades Per Day"])),
                    month["CAGR %"],
                    month["CAGR % Projection"],
                    month["Return $"],
                    month["Win %"],
                    month["AVG P&L %"],
                    month["Return / Drawdown (CALMAR)"],
                    month["Reward to Risk Ratio"],
                    month["Average Profit Per Trade %"],
                    month["Avg Winning Trade %"],
                    month.get("SPY Profit %", ""),
                    month.get("SPY Max Drawdown %", ""),
                ])
                month_start = pd.to_datetime(month["Period Start"])
                month_end = pd.to_datetime(month["Period End"])
                rows.extend(_build_preserved_trade_rows(trades_df, month_start, month_end, trade_price_cache))
            else:
                rows.append([
                    "", f"  {month_names[int(month['Month'])]}",
                    _fmt_date_short(month["Period Start"]),
                    _fmt_date_short(month["Period End"]),
                    month["Profit %"],
                    _fmt_num(month["TIMAR1"], 1),
                    month["Max Drawdown %"],
                    month["Time In Market %"],
                    month["Time In Cash%"],
                    month["TIMAR%"],
                    str(_parse_intlike(month["Total Trades"])),
                    str(_parse_intlike(month["AVG Trades Per Month"])),
                    str(_parse_intlike(month["Avg Trades Per Day"])),
                    month["CAGR %"],
                    month["CAGR % Projection"],
                    month["Return $"],
                    month["Win %"],
                    month["AVG P&L %"],
                    month["Return / Drawdown (CALMAR)"],
                    month["Reward to Risk Ratio"],
                    month["Average Profit Per Trade %"],
                    month["Avg Winning Trade %"],
                    month.get("SPY Profit %", ""),
                    month.get("SPY Max Drawdown %", ""),
                ])

    rows.append([""] * width)
    rows.append([""] * width)
    rows.append([""] * width)
    return pd.DataFrame(rows)


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    required_tickers = sorted(
        set(
            BEAR_SET_A
            + BEAR_SET_B
            + BULL_SET_A
            + BULL_SET_B
            + NORMAL_HOLDINGS
            + NORMAL_REFERENCES
            + ["TQQQ", "TECL", "UPRO", "UDOW", "BND"]
        )
    )
    master = build_master_frame(required_tickers)
    indicators = prepare_indicators(master, required_tickers)

    full_frames = []
    yearly_frames = []
    equity_frames = []
    monthly_frames = []
    trades_by_side: dict[str, pd.DataFrame] = {}
    equity_by_side: dict[str, pd.DataFrame] = {}
    for side in ("short_only", "long_only", "short_no_vix", "long_no_vix", "uvxy_only", "normal_only"):
        full_df, yearly_df, equity_df, trades_df = run_side_backtest(side, master, indicators)
        full_frames.append(full_df)
        yearly_frames.append(yearly_df)
        trades_by_side[side] = trades_df.copy()
        equity_by_side[side] = equity_df.copy()
        equity_df = equity_df.copy()
        equity_df["System"] = side
        equity_frames.append(equity_df)
        monthly_frames.append(compute_period_summaries(equity_df, trades_df, side, "MS"))

    full_out = pd.concat(full_frames, ignore_index=True)
    yearly_out = pd.concat(yearly_frames, ignore_index=True)
    equity_out = pd.concat(equity_frames, ignore_index=True)
    monthly_out = pd.concat(monthly_frames, ignore_index=True)

    full_path = OUTPUT_DIR / "serenity_side_full_summary.csv"
    yearly_path = OUTPUT_DIR / "serenity_side_yearly_summary.csv"
    equity_path = OUTPUT_DIR / "serenity_side_equity_curve.csv"
    blocks_path = OUTPUT_DIR / "serenity_side_blocks.csv"
    long_path = OUTPUT_DIR / "serenity_long_output.csv"
    short_path = OUTPUT_DIR / "serenity_short_output.csv"
    long_no_vix_path = OUTPUT_DIR / "serenity_long_no_vix_output.csv"
    short_no_vix_path = OUTPUT_DIR / "serenity_short_no_vix_output.csv"
    uvxy_only_path = OUTPUT_DIR / "serenity_uvxy_only_output.csv"
    normal_only_path = OUTPUT_DIR / "serenity_normal_only_output.csv"
    long_layout_path = OUTPUT_DIR / "serenity_long_layout.csv"
    short_layout_path = OUTPUT_DIR / "serenity_short_layout.csv"
    long_no_vix_layout_path = OUTPUT_DIR / "serenity_long_no_vix_layout.csv"
    short_no_vix_layout_path = OUTPUT_DIR / "serenity_short_no_vix_layout.csv"
    uvxy_only_layout_path = OUTPUT_DIR / "serenity_uvxy_only_layout.csv"
    normal_only_layout_path = OUTPUT_DIR / "serenity_normal_only_layout.csv"
    preserved_layout_path = ROOT / "New Smaller Systems - Serinity Fund BreakDown Monthly.csv"
    normal_only_preserved_layout_path = ROOT / "Normal Part Of SF BreakDown Monthly.csv"

    full_out.to_csv(full_path, index=False, encoding="utf-8-sig")
    yearly_out.to_csv(yearly_path, index=False, encoding="utf-8-sig")
    equity_out.to_csv(equity_path, index=False, encoding="utf-8-sig")
    build_block_csv(full_out, yearly_out).to_csv(blocks_path, index=False, encoding="utf-8-sig")

    long_full = full_out[full_out["Side"] == "long_only"].copy()
    long_yearly = yearly_out[yearly_out["Side"] == "long_only"].copy()
    short_full = full_out[full_out["Side"] == "short_only"].copy()
    short_yearly = yearly_out[yearly_out["Side"] == "short_only"].copy()
    long_no_vix_full = full_out[full_out["Side"] == "long_no_vix"].copy()
    long_no_vix_yearly = yearly_out[yearly_out["Side"] == "long_no_vix"].copy()
    short_no_vix_full = full_out[full_out["Side"] == "short_no_vix"].copy()
    short_no_vix_yearly = yearly_out[yearly_out["Side"] == "short_no_vix"].copy()
    uvxy_only_full = full_out[full_out["Side"] == "uvxy_only"].copy()
    uvxy_only_yearly = yearly_out[yearly_out["Side"] == "uvxy_only"].copy()
    normal_only_full = full_out[full_out["Side"] == "normal_only"].copy()
    normal_only_yearly = yearly_out[yearly_out["Side"] == "normal_only"].copy()
    spy_df = load_price_df("SPY")[["Date", "Adj_Close"]].copy()
    is_end = pd.Timestamp(rb.IS_END)
    oos_start = is_end + pd.Timedelta(days=1)
    long_extra_top = pd.concat(
        [
            summarize_equity_slice(equity_by_side["long_only"], trades_by_side["long_only"], "long_only", START_DATE, is_end, "is"),
            summarize_equity_slice(equity_by_side["long_only"], trades_by_side["long_only"], "long_only", oos_start, pd.Timestamp(equity_by_side["long_only"]["Date"].max()), "oos"),
        ],
        ignore_index=True,
        sort=False,
    )
    long_full = add_benchmark_columns(long_full, spy_df)
    long_extra_top = add_benchmark_columns(long_extra_top, spy_df)
    long_yearly = add_benchmark_columns(long_yearly, spy_df)

    long_rows = pd.concat([long_full.assign(RowType="total"), long_extra_top, long_yearly.assign(RowType="yearly")], ignore_index=True, sort=False)
    short_rows = pd.concat([short_full.assign(RowType="total"), short_yearly.assign(RowType="yearly")], ignore_index=True, sort=False)
    long_no_vix_rows = pd.concat([long_no_vix_full.assign(RowType="total"), long_no_vix_yearly.assign(RowType="yearly")], ignore_index=True, sort=False)
    short_no_vix_rows = pd.concat([short_no_vix_full.assign(RowType="total"), short_no_vix_yearly.assign(RowType="yearly")], ignore_index=True, sort=False)
    uvxy_only_rows = pd.concat([uvxy_only_full.assign(RowType="total"), uvxy_only_yearly.assign(RowType="yearly")], ignore_index=True, sort=False)
    normal_only_rows = pd.concat([normal_only_full.assign(RowType="total"), normal_only_yearly.assign(RowType="yearly")], ignore_index=True, sort=False)

    long_rows.to_csv(long_path, index=False, encoding="utf-8-sig")
    short_rows.to_csv(short_path, index=False, encoding="utf-8-sig")
    long_no_vix_rows.to_csv(long_no_vix_path, index=False, encoding="utf-8-sig")
    short_no_vix_rows.to_csv(short_no_vix_path, index=False, encoding="utf-8-sig")
    uvxy_only_rows.to_csv(uvxy_only_path, index=False, encoding="utf-8-sig")
    normal_only_rows.to_csv(normal_only_path, index=False, encoding="utf-8-sig")

    build_layout_csv(long_full, long_yearly, "Long Part Of SF", long_extra_top).to_csv(long_layout_path, index=False, encoding="utf-8-sig")
    build_layout_csv(short_full, short_yearly, "Short Part Of SF").to_csv(short_layout_path, index=False, encoding="utf-8-sig")
    build_layout_csv(long_no_vix_full, long_no_vix_yearly, "Long Part Of SF No VIX").to_csv(long_no_vix_layout_path, index=False, encoding="utf-8-sig")
    build_layout_csv(short_no_vix_full, short_no_vix_yearly, "Short Part Of SF No VIX").to_csv(short_no_vix_layout_path, index=False, encoding="utf-8-sig")
    build_layout_csv(uvxy_only_full, uvxy_only_yearly, "UVXY Part Of SF").to_csv(uvxy_only_layout_path, index=False, encoding="utf-8-sig")
    build_layout_csv(normal_only_full, normal_only_yearly, "Normal Part Of SF").to_csv(normal_only_layout_path, index=False, encoding="utf-8-sig")

    preserved_sections = [
        build_preserved_layout_csv(
            long_full,
            long_yearly,
            monthly_out[monthly_out["Side"] == "long_only"].copy(),
            "Long Part Of SF",
            long_extra_top,
            trades_by_side["long_only"].copy(),
        ),
        build_preserved_layout_csv(
            short_full,
            short_yearly,
            monthly_out[monthly_out["Side"] == "short_only"].copy(),
            "Short Part Of SF\n(With VIX)",
        ),
        build_preserved_layout_csv(
            short_no_vix_full,
            short_no_vix_yearly,
            monthly_out[monthly_out["Side"] == "short_no_vix"].copy(),
            "Short Part Of SF\n(Without VIX)",
        ),
        build_preserved_layout_csv(
            uvxy_only_full,
            uvxy_only_yearly,
            monthly_out[monthly_out["Side"] == "uvxy_only"].copy(),
            "UVXY Part Of SF",
        ),
    ]
    pd.concat(preserved_sections, ignore_index=True).to_csv(preserved_layout_path, index=False, header=False, encoding="utf-8-sig")

    build_preserved_layout_csv(
        normal_only_full,
        normal_only_yearly,
        monthly_out[monthly_out["Side"] == "normal_only"].copy(),
        "Normal Part Of SF",
    ).to_csv(normal_only_preserved_layout_path, index=False, header=False, encoding="utf-8-sig")

    print(f"Full summary : {full_path}")
    print(f"Yearly summary: {yearly_path}")
    print(f"Equity curve : {equity_path}")
    print(f"Block summary : {blocks_path}")
    print(f"Long output  : {long_path}")
    print(f"Short output : {short_path}")
    print(f"Long no VIX  : {long_no_vix_path}")
    print(f"Short no VIX : {short_no_vix_path}")
    print(f"UVXY only    : {uvxy_only_path}")
    print(f"Normal only  : {normal_only_path}")
    print(f"Long layout  : {long_layout_path}")
    print(f"Short layout : {short_layout_path}")
    print(f"Long NV layout: {long_no_vix_layout_path}")
    print(f"Short NV layout: {short_no_vix_layout_path}")
    print(f"UVXY layout  : {uvxy_only_layout_path}")
    print(f"Normal layout: {normal_only_layout_path}")
    print(f"Preserved layout: {preserved_layout_path}")
    print(f"Normal monthly preserved: {normal_only_preserved_layout_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
