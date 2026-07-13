from __future__ import annotations

import numpy as np
import pandas as pd


def calc_sma(values: np.ndarray, window: int) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if window <= 0:
        raise ValueError("window must be positive")
    out = pd.Series(arr).rolling(window, min_periods=window).mean().to_numpy(dtype=float)
    return out


def calc_ema(values: np.ndarray, window: int) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if window <= 0:
        raise ValueError("window must be positive")
    out = pd.Series(arr).ewm(span=window, adjust=False, min_periods=window).mean().to_numpy(dtype=float)
    return out


def calc_rsi_wilder(values: np.ndarray, period: int) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if period <= 0:
        raise ValueError("period must be positive")
    if arr.size == 0:
        return np.array([], dtype=float)

    delta = np.diff(arr, prepend=np.nan)
    gain = np.where(delta > 0.0, delta, 0.0)
    loss = np.where(delta < 0.0, -delta, 0.0)

    gain_s = pd.Series(gain)
    loss_s = pd.Series(loss)
    avg_gain = gain_s.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss_s.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.to_numpy(dtype=float, copy=True)

    zero_loss = avg_loss.to_numpy(dtype=float) == 0.0
    zero_gain = avg_gain.to_numpy(dtype=float) == 0.0
    rsi[zero_loss & ~zero_gain] = 100.0
    rsi[zero_loss & zero_gain] = 50.0
    return rsi


def rolling_min_dollar_volume(close: np.ndarray, volume: np.ndarray, window: int = 3) -> np.ndarray:
    dollars = pd.Series(np.asarray(close, dtype=float) * np.asarray(volume, dtype=float))
    return dollars.rolling(window, min_periods=window).min().to_numpy(dtype=float)
