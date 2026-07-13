from __future__ import annotations

import csv
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
MB_SCRIPTS = ROOT.parent / "Automation Code" / "MB Systems" / "matrix_bt" / "scripts"
if str(MB_SCRIPTS) not in sys.path:
    sys.path.append(str(MB_SCRIPTS))

import run_backtester as rb  # type: ignore
import run_best1_single_level_lt_custom as opt  # type: ignore

INPUT = Path(
    os.environ.get(
        "SMALL_SYSTEMS_INPUT",
        str(ROOT / "New Smaller Systems - Optimised Branches vs Non Optimised Branches (4).csv"),
    )
)
OUTPUT = Path(
    os.environ.get(
        "SMALL_SYSTEMS_COMBINED_OUTPUT",
        str(ROOT / "small_systems_combined_from_sheet.csv"),
    )
)

TICKER_TITLES = {
    "QQQ - NASDAQ": "QQQ",
    "SPY -  S&P 500": "SPY",
    "DIA - Dow Jones": "DIA",
    "DIA- DOW": "DIA",
    "XLK - Technology": "XLK",
}
TICKER_ORDER = {"QQQ": 0, "SPY": 1, "DIA": 2, "XLK": 3}
SELECTOR_ORDER = {"Trade Efficiency": 0, "CAGR Projection": 1, "TIMAR1": 2}
TIM_BUCKET_ORDER = {"2%": 2, "3%": 3, "4%": 4, "5%": 5}
SAMPLES = {"In Sample": "IS", "Out Of Sample": "OOS"}
SELECTORS = {"Trade Efficiency", "CAGR Projection", "TIMAR1"}
EXIT_BLOCKS = {"QS / RSI", "RSI Only", "QS Only"}
TIM_BUCKET_SUFFIX = "Time in Market"

SHEET_COLUMNS = [
    "Condition",
    "Period Start",
    "Period End",
    "Best Exit",
    "Best MA",
    "TIMAR1",
    "Max DD %",
    "SPY Max DD",
    "Time In Market %",
    "Time In Cash%",
    "TIMAR%",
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

OUTPUT_COLUMNS = [
    "Ticker",
    "Selector Group",
    "TIM Bucket",
    "System Name",
    "Branches",
    "IS/OOS",
    "Branch Details",
    "Period Start",
    "Period End",
    "TIMAR1",
    "Max DD %",
    "SPY Max DD",
    "Time In Market %",
    "Time In Cash%",
    "TIMAR%",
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


def ratio_to_float(value: object) -> float:
    text = str(value or "").replace(",", "").strip()
    if not text:
        return 0.0
    return float(text)


def format_money(value: float) -> str:
    return f"${value:,.0f}" if value >= 0 else f"-${abs(value):,.0f}"


def read_sheet(path: Path) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    current_ticker = ""
    current_sample = ""
    current_bucket = ""
    current_exit_block = ""

    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        for row in reader:
            row = list(row)
            if len(row) < len(SHEET_COLUMNS) + 1:
                row.extend([""] * (len(SHEET_COLUMNS) + 1 - len(row)))
            first = (row[0] or "").strip()

            if first in TICKER_TITLES:
                current_ticker = TICKER_TITLES[first]
                current_sample = ""
                current_bucket = ""
                current_exit_block = ""
                continue
            if first in SAMPLES:
                current_sample = SAMPLES[first]
                current_bucket = ""
                current_exit_block = ""
                continue
            if first.endswith(TIM_BUCKET_SUFFIX):
                current_bucket = first.split("%", 1)[0].strip() + "%"
                current_exit_block = ""
                continue
            if first in EXIT_BLOCKS:
                current_exit_block = first
                continue
            if first not in SELECTORS:
                continue
            if not current_ticker or not current_sample or not current_bucket:
                continue

            values = row[1 : len(SHEET_COLUMNS) + 1]
            record = {
                "Ticker": current_ticker,
                "Selector Group": first,
                "TIM Bucket": current_bucket,
                "IS/OOS": current_sample,
                "Exit Block": current_exit_block,
            }
            for key, value in zip(SHEET_COLUMNS, values):
                record[key] = (value or "").strip()
            records.append(record)

    return records


def dedupe_system_rows(is_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    by_condition: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in is_rows:
        by_condition[row["Condition"]].append(row)

    survivors: list[dict[str, str]] = []
    for rows in by_condition.values():
        unique_by_metrics: dict[tuple[str, ...], dict[str, str]] = {}
        for row in rows:
            metric_signature = tuple(row[col] for col in SHEET_COLUMNS)
            if metric_signature not in unique_by_metrics:
                unique_by_metrics[metric_signature] = row

        candidates = list(unique_by_metrics.values())
        if len(candidates) == 1:
            survivors.append(candidates[0])
            continue

        candidates.sort(
            key=lambda row: (
                pct_to_float(row["W% x PL%\n(Trade Eff)"]),
                pct_to_float(row["CAGR % Projection"]),
                row["Best Exit"],
            ),
            reverse=True,
        )
        survivors.append(candidates[0])

    survivors.sort(key=lambda row: (row["Condition"], row["Best Exit"]))
    return survivors


def parse_condition(condition: str) -> tuple[int, int]:
    match = re.fullmatch(r"(\d+)d RSI [A-Z]+ LT(\d+)", condition.strip())
    if not match:
        raise ValueError(f"Unsupported condition format: {condition}")
    return int(match.group(1)), int(match.group(2))


def build_selected_branches(rows: list[dict[str, str]]) -> tuple[list[object], str]:
    selected = []
    details: list[str] = []
    for row in rows:
        period, threshold = parse_condition(row["Condition"])
        branch_row = {
            "Ticker": row["Ticker"],
            "Condition": row["Condition"],
            "Period": period,
            "Threshold": threshold,
            "Best Exit": row["Best Exit"],
            "Best MA": row["Best MA"],
        }
        selected.append(opt.build_selected_branch(branch_row))
        details.append(f"{row['Condition']} | {row['Best Exit']}")
    return selected, " || ".join(details)


def summarize_system_slice_full(
    sample: str,
    port_eq: pd.Series,
    invested_pct: pd.Series,
    port_trades: pd.DataFrame,
    spy_adj: pd.Series,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> dict[str, object] | None:
    eq_part = port_eq[(port_eq.index >= start) & (port_eq.index <= end)].copy()
    if eq_part.empty:
        return None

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

    if port_trades.empty:
        period_trades = pd.DataFrame()
    else:
        exits = pd.to_datetime(port_trades["exit_date"])
        period_trades = port_trades[(exits >= eq_part.index[0]) & (exits <= eq_part.index[-1])].copy()

    total_trades = len(period_trades)
    if period_trades.empty:
        win_pct = avg_pnl_pct = avg_profit_per_trade_pct = avg_winning_trade_pct = reward_to_risk = 0.0
        avg_holding_period = 0.0
        max_holding_period = 0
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

        trading_index = pd.DatetimeIndex(port_eq.index)
        holding_periods: list[int] = []
        for _, trade in period_trades.iterrows():
            entry = pd.Timestamp(trade["entry_date"])
            exit_ = pd.Timestamp(trade["exit_date"])
            holding_periods.append(int(((trading_index >= entry) & (trading_index <= exit_)).sum()))
        avg_holding_period = float(np.mean(holding_periods)) if holding_periods else 0.0
        max_holding_period = int(max(holding_periods)) if holding_periods else 0

    spy_profit, spy_max_dd = opt.compute_spy_slice_metrics(spy_adj, eq_part.index[0], eq_part.index[-1])
    trade_eff = (win_pct / 100.0) * (avg_pnl_pct / 100.0) * 100.0
    trade_eff_x_cagr_projection = trade_eff * (cagr_projection / 100.0)

    return {
        "IS/OOS": sample,
        "Period Start": str(eq_part.index[0].date()),
        "Period End": str(eq_part.index[-1].date()),
        "TIMAR1": rb.fmt_ratio(timar1, 2),
        "Max DD %": rb.fmt_pct(max_dd_pct, 1),
        "SPY Max DD": spy_max_dd,
        "Time In Market %": rb.fmt_pct(tim_pct, 1),
        "Time In Cash%": rb.fmt_pct(time_in_cash_pct, 1),
        "TIMAR%": rb.fmt_pct(timar, 1),
        "Total Trades": total_trades,
        "AVG Holding Period": round(avg_holding_period, 1),
        "Max Holding Period": max_holding_period,
        "CAGR %": rb.fmt_pct(cagr, 1),
        "CAGR % Projection": rb.fmt_pct(cagr_projection, 1),
        "Return $": format_money(end_val - start_val),
        "SPY Profit %": spy_profit,
        "Trade EFF x CAGR 100%": round(trade_eff_x_cagr_projection, 2),
        "W% x PL%\n(Trade Eff)": rb.fmt_pct(trade_eff, 1),
        "Win %": rb.fmt_pct(win_pct, 0),
        "AVG P&L %": rb.fmt_pct(avg_pnl_pct, 2),
        "Return / Drawdown (CALMAR)": rb.fmt_ratio(rtdd, 2),
        "Reward to Risk Ratio": rb.fmt_ratio(reward_to_risk, 2),
        "Average Profit Per Trade %": rb.fmt_pct(avg_profit_per_trade_pct, 2),
        "Avg Winning Trade %": rb.fmt_pct(avg_winning_trade_pct, 2),
        "Profit %": rb.fmt_pct(profit_pct, 1),
    }


def build_system_results_full(selected_branches: list[object]) -> list[dict[str, object]]:
    curves: list[pd.Series] = []
    trades_by_component: dict[str, pd.DataFrame] = {}
    for branch in selected_branches:
        df = opt.load_price_df(branch.ticker)
        df = opt.trim_to_start_date(df)
        if df is None or df.empty:
            continue
        curve, trades_df = opt.replay_branch(branch, df, branch.best_exit)
        if curve is None or curve.empty:
            continue
        curves.append(curve)
        trades_by_component[str(curve.name)] = trades_df if trades_df is not None else pd.DataFrame()

    if not curves:
        raise RuntimeError("No branch equity curves were produced for the selected system.")

    curve_df = pd.concat(curves, axis=1, sort=True).sort_index(axis=1).ffill().fillna(0.0).sort_index()
    port_eq, port_trades, invested_pct, _active_counts = opt.simulate_portfolio_with_cap(curve_df, trades_by_component, 0.25)
    spy_adj = opt.load_spy_benchmark()

    rows: list[dict[str, object]] = []
    is_start = pd.Timestamp(port_eq.index[0])
    is_end = min(opt.IS_END_DATE, pd.Timestamp(port_eq.index[-1]))
    oos_start = max(opt.OOS_START_DATE, pd.Timestamp(port_eq.index[0]))
    oos_end = pd.Timestamp(port_eq.index[-1])

    is_row = summarize_system_slice_full("IS", port_eq, invested_pct, port_trades, spy_adj, is_start, is_end)
    if is_row is not None:
        rows.append(is_row)
    oos_row = summarize_system_slice_full("OOS", port_eq, invested_pct, port_trades, spy_adj, oos_start, oos_end)
    if oos_row is not None:
        rows.append(oos_row)
    return rows


def build_combined_system_rows(records: list[dict[str, str]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for record in records:
        key = (record["Ticker"], record["Selector Group"], record["TIM Bucket"])
        grouped[key].append(record)

    out: list[dict[str, object]] = []
    for key in sorted(
        grouped.keys(),
        key=lambda x: (
            TICKER_ORDER.get(x[0], 99),
            SELECTOR_ORDER.get(x[1], 99),
            TIM_BUCKET_ORDER.get(x[2], 99),
        ),
    ):
        ticker, selector, tim_bucket = key
        is_rows = [row for row in grouped[key] if row["IS/OOS"] == "IS"]
        survivors = dedupe_system_rows(is_rows)
        selected_branches, branch_details = build_selected_branches(survivors)
        system_rows = build_system_results_full(selected_branches)
        branch_count = len(survivors)
        system_name = f"{ticker} | {selector} | {tim_bucket} TIM"

        for system_row in system_rows:
            out_row = {col: "" for col in OUTPUT_COLUMNS}
            out_row["Ticker"] = ticker
            out_row["Selector Group"] = selector
            out_row["TIM Bucket"] = tim_bucket
            out_row["System Name"] = system_name
            out_row["Branches"] = branch_count
            out_row["Branch Details"] = branch_details
            for col, value in system_row.items():
                if col in out_row:
                    out_row[col] = value
            out.append(out_row)

    return out


def main() -> int:
    records = read_sheet(INPUT)
    output_rows = build_combined_system_rows(records)
    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(output_rows)
    print(f"Read {len(records)} optimized rows from {INPUT}")
    print(f"Wrote {len(output_rows)} combined system rows to {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
