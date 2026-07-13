from __future__ import annotations

import re
from pathlib import Path
import sys
import os

import pandas as pd


ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import build_leverage_etfs_combos_same_layout_new_branches as lev


SOURCE = Path(os.environ.get("TRADE_METRICS_SOURCE", ROOT / "New Smaller Systems - Profit selection OOS based on in simple.csv"))
OUTPUT = Path(os.environ.get("TRADE_METRICS_OUTPUT", ROOT / "New Smaller Systems - Corrected Calender Including All ETFs.csv"))
CONDITION_RE = re.compile(r"^(\d+)d RSI ([A-Z]+) LT(\d+)$")


def pct_number(value):
    text = str(value or "").replace("%", "").replace(",", "").strip()
    return float(text) if text else 0.0


def parse_trade_date(value: str) -> pd.Timestamp:
    return pd.to_datetime(value.strip().split(" ", 1)[1], format="%m-%d-%y")


def branch_data(condition: str):
    period, ticker, threshold = CONDITION_RE.fullmatch(condition).groups()
    branch = lev.build_branch(ticker, int(period), int(threshold))
    price = lev.opt.trim_to_start_date(lev.opt.load_price_df(ticker))
    curve, trades = lev.opt.replay_branch(branch, price, "rsi_or_qs")
    trades = trades.copy()
    trades["entry_date"] = pd.to_datetime(trades["entry_date"]).dt.normalize()
    trades["exit_date"] = pd.to_datetime(trades["exit_date"]).dt.normalize()
    return curve.astype(float).sort_index(), trades


def trade_metrics(curve, trade, profit, spy):
    entry = pd.Timestamp(trade["entry_date"])
    exit_date = pd.Timestamp(trade["exit_date"])
    segment = curve[(curve.index >= entry) & (curve.index <= exit_date)].copy()
    earlier = curve[curve.index < entry]
    baseline = float(earlier.iloc[-1]) if not earlier.empty else 0.0
    equity = 100_000.0 + segment - baseline
    invested = pd.Series(100.0, index=equity.index, name="InvestedPct")
    metrics = lev.summarize_system_slice_full(
        "Trade", equity, invested, pd.DataFrame([trade]), spy, equity.index[0], equity.index[-1]
    )
    tim = pct_number(metrics.get("Time In Market %", ""))
    max_dd = pct_number(metrics.get("Max DD %", ""))
    projection = profit / (tim / 100.0) if tim else 0.0
    win = 100.0 if profit > 0.0 else 0.0
    trade_eff = (win / 100.0) * profit
    metrics.update(
        {
            "CAGR %": f"{profit:.1f}%",
            "CAGR % Projection": f"{projection:.1f}%",
            "TIMAR1": round(projection / max_dd, 2) if max_dd else 0.0,
            "Trade EFF x CAGR 100%": f"{trade_eff * projection:.2f}%",
            "W% x PL%\n(Trade Eff)": f"{trade_eff:.2f}%",
            "Win %": f"{win:.0f}%",
            "AVG P&L %": f"{profit:.2f}%",
            "Average Profit Per Trade %": f"{profit:.2f}%",
            "Avg Winning Trade %": f"{profit:.2f}%" if profit > 0.0 else "0.00%",
            "Total Trades": 1,
            "MB Time In Market %": f"{100.0 / len(equity):.2f}%" if len(equity) else "",
        }
    )
    return metrics


def main() -> int:
    raw = pd.read_csv(SOURCE, header=None, dtype=str, keep_default_na=False)
    header = raw.iloc[1].tolist()
    data = raw.iloc[2:].copy().astype(object)
    data.columns = header
    selected_mask = data["Selection"].eq("P/S") & data["Condition"].str.contains(r"RSI.*LT", regex=True, na=False)
    selected = data[selected_mask]

    inverse = selected["Condition"].str.extract(r" RSI (SCO|KOLD|SOXS|SQQQ|QID|SPXU|TECS|ZSL|SDOW|SDS|GLL|DXD|ERY|YANG) ", expand=False)
    if inverse.notna().any():
        raise RuntimeError("Source unexpectedly contains inverse conditions")

    spy = lev.opt.load_spy_benchmark()
    cache = {}
    metric_columns = {
        "SPY Profit %": "SPY Profit %",
        "TIMAR1": "TIMAR1",
        "Max DD %": "Max DD %",
        "SPY Max DD": "SPY Max DD",
        "Win %": "Win %",
        "Brian's\nTime In Market %": "Time In Market %",
        "MB \nTime In Market %": "MB Time In Market %",
        "Time In Cash%": "Time In Cash%",
        "Total Trades": "Total Trades",
        "AVG Holding Period": "AVG Holding Period",
        "Max Holding Period": "Max Holding Period",
        "CAGR %": "CAGR %",
        "Brian's\nCAGR % Projection": "CAGR % Projection",
        "Trade EFF x CAGR 100%": "Trade EFF x CAGR 100%",
        "W% x PL%\n(Trade Eff)": "W% x PL%\n(Trade Eff)",
        "AVG P&L %": "AVG P&L %",
        "Return / Drawdown (CALMAR)": "Return / Drawdown (CALMAR)",
        "Reward to Risk Ratio": "Reward to Risk Ratio",
        "Average Profit Per Trade %": "Average Profit Per Trade %",
        "Avg Winning Trade %": "Avg Winning Trade %",
    }

    for position, (index, row) in enumerate(selected.iterrows(), start=1):
        condition = row["Condition"]
        if condition not in cache:
            cache[condition] = branch_data(condition)
        curve, trades = cache[condition]
        entry = parse_trade_date(row["Buy Date"])
        matches = trades[trades["entry_date"].eq(entry)]
        if matches.empty:
            raise RuntimeError(f"Trade not found: {condition} on {entry.date()}")
        trade = matches.iloc[0]
        metrics = trade_metrics(curve, trade, pct_number(row["Profit %"]), spy)
        for output_column, metric_name in metric_columns.items():
            data.at[index, output_column] = metrics.get(metric_name, "")
        if position % 100 == 0 or position == len(selected):
            print(f"Metrics: {position}/{len(selected)}", flush=True)

    output = pd.concat([raw.iloc[:2], data.set_axis(raw.columns, axis=1)], ignore_index=True)
    output.to_csv(OUTPUT, index=False, header=False, encoding="utf-8-sig")
    print(f"Selected trades with metrics: {len(selected)}", flush=True)
    print(f"Duplicate rows preserved: {len(data) - len(selected) - data['Date'].str.fullmatch(r'20\d{2}|[A-Z]+', na=False).sum()}", flush=True)
    print(f"Wrote {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
