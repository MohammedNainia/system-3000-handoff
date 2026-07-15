from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent


def read_tickers(path: Path) -> list[str]:
    tickers: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        ticker = raw.strip().upper()
        if ticker and not ticker.startswith("#") and ticker not in tickers:
            tickers.append(ticker)
    return tickers


def load_tickers(groups: list[str]) -> list[str]:
    tickers: list[str] = ["SPY"]
    for group in groups:
        path = ROOT / "tickers" / f"{group}.txt"
        if not path.exists():
            raise FileNotFoundError(f"Missing ticker file: {path}")
        for ticker in read_tickers(path):
            if ticker not in tickers:
                tickers.append(ticker)
    return tickers


def normalize_yfinance_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = [col[0] for col in frame.columns]
    frame = frame.reset_index()
    rename = {
        "Adj Close": "Adj_Close",
        "Date": "Date",
        "Open": "Open",
        "High": "High",
        "Low": "Low",
        "Close": "Close",
        "Volume": "Volume",
    }
    frame = frame.rename(columns=rename)
    if "Adj_Close" not in frame.columns:
        frame["Adj_Close"] = frame["Close"]
    needed = ["Date", "Open", "High", "Low", "Close", "Adj_Close", "Volume"]
    for column in needed:
        if column not in frame.columns:
            frame[column] = 0 if column == "Volume" else pd.NA
    out = frame[needed].copy()
    out["Date"] = pd.to_datetime(out["Date"]).dt.strftime("%Y-%m-%d")
    out = out.dropna(subset=["Date", "Close", "Adj_Close"]).sort_values("Date")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Download ETF data into the local data folder.")
    parser.add_argument("--groups", nargs="+", default=["leveraged", "nonlev_old", "nonlev_new"])
    parser.add_argument("--start", default="1990-01-01")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--sleep", type=float, default=0.5, help="Seconds to sleep between ticker downloads.")
    parser.add_argument("--force", action="store_true", help="Redownload even if a CSV already exists.")
    args = parser.parse_args()

    try:
        import yfinance as yf
    except ImportError as exc:
        raise SystemExit("Missing dependency: pip install yfinance") from exc

    data_dir = ROOT / args.data_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    tickers = load_tickers(args.groups)
    print(f"Downloading {len(tickers)} tickers into {data_dir}", flush=True)

    failures: list[tuple[str, str]] = []
    for index, ticker in enumerate(tickers, start=1):
        output = data_dir / f"{ticker}.csv"
        if output.exists() and not args.force:
            print(f"[{index}/{len(tickers)}] {ticker}: exists, skipping", flush=True)
            continue
        try:
            frame = yf.download(
                ticker,
                start=args.start,
                progress=False,
                auto_adjust=False,
                actions=False,
                threads=False,
            )
            out = normalize_yfinance_frame(frame)
            if out.empty:
                raise RuntimeError("empty download")
            out.to_csv(output, index=False)
            print(f"[{index}/{len(tickers)}] {ticker}: {len(out)} rows -> {output.name}", flush=True)
        except Exception as exc:
            failures.append((ticker, str(exc)))
            print(f"[{index}/{len(tickers)}] {ticker}: FAILED - {exc}", flush=True)
        time.sleep(max(0.0, args.sleep))

    if failures:
        fail_path = data_dir / "download_failures.csv"
        pd.DataFrame(failures, columns=["Ticker", "Error"]).to_csv(fail_path, index=False)
        print(f"Failures: {len(failures)} -> {fail_path}", flush=True)
    print("Done", flush=True)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
