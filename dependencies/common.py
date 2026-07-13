from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "config"
DATA_DIR = Path(os.environ.get("RUN_DATA_DIR", str(ROOT / "data")))
RESULTS_DIR = ROOT / "results"


@dataclass(frozen=True)
class Scenario:
    key: str
    label: str
    entry_ma: int | None
    exit_style: str


def load_settings() -> dict:
    with (CONFIG_DIR / "settings.json").open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_tickers() -> list[str]:
    override_file = os.environ.get("RUN_TICKERS_FILE", "").strip()
    source_path = Path(override_file) if override_file else (CONFIG_DIR / "tickers.txt")
    tickers = []
    with source_path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            value = raw.strip().upper()
            if value and not value.startswith("#"):
                tickers.append(value)
    seen = set()
    ordered = []
    for ticker in tickers:
        if ticker not in seen:
            seen.add(ticker)
            ordered.append(ticker)
    return ordered


def load_scenarios(settings: dict) -> list[Scenario]:
    return [
        Scenario(
            key=str(item["key"]),
            label=str(item["label"]),
            entry_ma=item.get("entry_ma"),
            exit_style=str(item["exit_style"]),
        )
        for item in settings.get("scenarios", [])
    ]


def ensure_dirs() -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def condition_label(ticker: str, period: int, mode: str, threshold: int) -> str:
    return f"{period}d RSI {ticker} {mode.upper()}{threshold}"


def mode_order(mode: str) -> int:
    return 0 if str(mode).lower() == "lt" else 1


def read_price_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["Date"])
    rename_map = {}
    if "Adj Close" in df.columns and "Adj_Close" not in df.columns:
        rename_map["Adj Close"] = "Adj_Close"
    if rename_map:
        df = df.rename(columns=rename_map)
    for col in ["Close", "Adj_Close", "High", "Volume"]:
        if col not in df.columns:
            if col == "Adj_Close":
                df[col] = df["Close"]
            elif col == "High":
                df[col] = df["Close"]
            elif col == "Volume":
                df[col] = 0
            else:
                raise ValueError(f"Missing required column: {col}")
    df = df[["Date", "Close", "Adj_Close", "High", "Volume"]].copy()
    df = df.dropna(subset=["Date", "Close", "Adj_Close"]).sort_values("Date").reset_index(drop=True)
    return df


def unique_in_order(values: Iterable[str]) -> list[str]:
    seen = set()
    ordered = []
    for value in values:
        if value not in seen:
            seen.add(value)
            ordered.append(value)
    return ordered
