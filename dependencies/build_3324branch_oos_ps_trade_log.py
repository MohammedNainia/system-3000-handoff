from __future__ import annotations

import csv
from pathlib import Path
import re
import sys
import time

import pandas as pd


ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import add_selected_trade_metrics_to_no_inverse_calendar as metricmod
import build_core_metrics_ps_trade_log as layout
import build_leverage_etfs_combos_same_layout_new_branches as engine


BRANCH_SOURCE = ROOT / "69etf_direct_min30_is_profit_min3_is_timar_branch_list.csv"
REFERENCE = ROOT / "New Smaller Systems - Profit selection OOS based on in simple.csv"
OUTPUT = ROOT / "69etf_3324branch_oos_ps_trade_log_with_duplicates.csv"
START = pd.Timestamp("2020-01-01")
END = pd.Timestamp("2026-12-31")
WIDTH = 29
CONDITION_RE = re.compile(r"^(\d+)d RSI ([A-Z]+) LT(\d+)$")


def number(value):
    return float(str(value).replace("%", "").replace(",", ""))


def load_branches():
    data = pd.read_csv(BRANCH_SOURCE, dtype=str, keep_default_na=False)
    data = data.drop_duplicates("Condition", keep="first")
    if len(data) != 3324:
        raise RuntimeError(f"Expected 3324 branches, found {len(data)}")
    profit = dict(zip(data["Condition"], data["IS Profit %"].map(number)))
    branches = []
    for condition in data["Condition"]:
        period, ticker, threshold = CONDITION_RE.fullmatch(condition).groups()
        branches.append((ticker, int(period), int(threshold)))
    return branches, profit


def choose_ps(raw, profit):
    selected = raw.copy()
    selected["_profit"] = selected["condition"].map(profit)
    return (
        selected.sort_values(
            ["entry_date", "_profit", "branch_rank", "exit_date", "condition"],
            ascending=[True, False, True, True, True],
        )
        .drop_duplicates("entry_date", keep="first")
        .drop(columns="_profit")
        .reset_index(drop=True)
    )


def load_with_progress(branches):
    started = time.time()
    frames = []
    curves = {}
    trades_by_component = {}
    total = len(branches)
    signal_rows = 0
    for branch_rank, (ticker, period, threshold) in enumerate(branches, start=1):
        branch = engine.build_branch(ticker, period, threshold)
        price = engine.opt.trim_to_start_date(engine.opt.load_price_df(ticker))
        if price is not None and not price.empty:
            curve, trades = engine.opt.replay_branch(branch, price, "rsi_or_qs")
            if curve is not None and not curve.empty and trades is not None and not trades.empty:
                component = branch.condition
                curves[component] = curve.rename(component)
                trade_frame = trades.copy().reset_index(drop=True)
                trade_frame["entry_date"] = pd.to_datetime(trade_frame["entry_date"]).dt.normalize()
                trade_frame["exit_date"] = pd.to_datetime(trade_frame["exit_date"]).dt.normalize()
                trade_frame["branch_rank"] = branch_rank - 1
                trade_frame["component"] = component
                trade_frame["kind"] = engine.classify_branch(component)
                trades_by_component[component] = trade_frame
                count = len(trade_frame)
                signal_rows += count
                frames.append(pd.DataFrame({
                    "trade_id": [f"{component}__{index}" for index in range(count)],
                    "condition": component,
                    "entry_date": trade_frame["entry_date"].to_numpy(),
                    "exit_date": trade_frame["exit_date"].to_numpy(),
                    "branch_rank": branch_rank - 1,
                    "kind": engine.classify_branch(component),
                    "pnl_pct": trade_frame["pnl_pct"].to_numpy(),
                    "pnl_dollar": trade_frame["pnl_dollar"].to_numpy(),
                    "exit_reason": trade_frame["exit_reason"].to_numpy(),
                }))
        if branch_rank % 25 == 0 or branch_rank == total:
            elapsed = time.time() - started
            eta = elapsed / branch_rank * (total - branch_rank)
            print(
                f"[REPLAY {branch_rank}/{total}] signal rows={signal_rows:,}"
                f" | elapsed={elapsed/60:.1f}m | ETA={eta/60:.1f}m",
                flush=True,
            )
    if not frames:
        raise RuntimeError("No branch trades were generated")
    raw = pd.concat(frames, ignore_index=True)
    raw = raw.sort_values(["entry_date", "branch_rank", "exit_date", "condition"]).reset_index(drop=True)
    return raw, curves, trades_by_component


def summary_row(label, selected, portfolio, spy, start, end):
    row = layout.summary_row(label, selected, portfolio, spy, start, end)
    mask = pd.to_datetime(selected["entry_date"]).between(start, end)
    row[4] = int(selected.loc[mask, "overlap_count"].sum())
    return row


def selected_metrics(condition, entry, profit_pct, spy, cache):
    if condition not in cache:
        cache[condition] = metricmod.branch_data(condition)
    curve, trades = cache[condition]
    match = trades[trades["entry_date"].eq(entry)]
    if match.empty:
        raise RuntimeError(f"Trade not found: {condition} on {entry.date()}")
    return metricmod.trade_metrics(curve, match.iloc[0], profit_pct, spy)


def detail_rows(group, selected_id, profit, spy, cache):
    group = group.copy()
    group["_chosen"] = group["trade_id"].eq(selected_id)
    group["_profit"] = group["condition"].map(profit)
    group = group.sort_values(["_chosen", "_profit", "branch_rank"], ascending=[False, False, True])
    rows = []
    for index, (_, trade) in enumerate(group.iterrows()):
        entry = pd.Timestamp(trade["entry_date"])
        row = [""] * WIDTH
        row[0] = engine.fmt_trade_date(entry)
        row[1] = trade["condition"]
        row[5] = engine.fmt_trade_date(entry)
        row[6] = engine.fmt_trade_date(pd.Timestamp(trade["exit_date"]))
        row[7] = f"{float(trade['pnl_pct']):.2f}%"
        row[9] = engine.fmt_money(float(trade["pnl_dollar"]))
        if index == 0:
            row[3] = "P/S"
            row[4] = len(group) - 1
            metrics = selected_metrics(
                trade["condition"], entry, float(trade["pnl_pct"]), spy, cache
            )
            mapping = {
                8: "SPY Profit %", 10: "TIMAR1", 11: "Max DD %",
                12: "SPY Max DD", 13: "Win %", 14: "Time In Market %",
                15: "MB Time In Market %", 16: "Time In Cash%",
                17: "Total Trades", 18: "AVG Holding Period",
                19: "Max Holding Period", 20: "CAGR %",
                21: "CAGR % Projection", 22: "Trade EFF x CAGR 100%",
                23: "W% x PL%\n(Trade Eff)", 24: "AVG P&L %",
                25: "Return / Drawdown (CALMAR)", 26: "Reward to Risk Ratio",
                27: "Average Profit Per Trade %", 28: "Avg Winning Trade %",
            }
            for column, metric in mapping.items():
                row[column] = metrics.get(metric, "")
        rows.append(row)
    return rows


def main():
    branches, profit = load_branches()
    print(f"Loading and replaying {len(branches)} branches", flush=True)
    raw, curves, trades = load_with_progress(branches)
    raw["entry_date"] = pd.to_datetime(raw["entry_date"]).dt.normalize()
    raw = raw[raw["entry_date"].between(START, END)].copy()
    print(f"OOS signal rows: {len(raw):,}", flush=True)
    selected = choose_ps(raw, profit)
    overlap = raw.groupby("entry_date").size().sub(1)
    selected["overlap_count"] = selected["entry_date"].map(overlap).astype(int)

    used = set(selected["condition"])
    curves = {key: value for key, value in curves.items() if key in used}
    trades = {key: value for key, value in trades.items() if key in used}
    portfolio = engine.build_portfolio("69 ETF P/S OOS", selected, curves, trades)
    spy = engine.opt.load_spy_benchmark()
    last_date = min(pd.Timestamp(portfolio[0].index[-1]), END)
    groups = {pd.Timestamp(date): frame for date, frame in raw.groupby("entry_date", sort=False)}
    selected_ids = selected.set_index("entry_date")["trade_id"].to_dict()
    metric_cache = {}

    reference = pd.read_csv(REFERENCE, header=None, dtype=str, keep_default_na=False)
    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        title = (
            "69 ETF Direct-Filter Profit Selection Trade Log\n\n"
            f"1 Trade Per Day | {len(selected)} Unique Trades | {len(branches)} Unique Branches\n\n"
            "IS Profit >=30% | IS TIMAR1 >=3 | Minimum 40 IS Trades\n\n"
            f"Overlapping Signals Retained: {int(selected['overlap_count'].sum()):,}\n\n"
            "$100k Fixed Total Capital | Highest IS Profit % Wins"
        )
        writer.writerow([title] + [""] * (WIDTH - 1))
        writer.writerow(reference.iloc[1].tolist()[:WIDTH])
        processed = 0
        for year in range(last_date.year, START.year - 1, -1):
            year_start = pd.Timestamp(year, 1, 1)
            year_end = min(pd.Timestamp(year, 12, 31), last_date)
            writer.writerow(summary_row(str(year), selected, portfolio, spy, year_start, year_end))
            max_month = year_end.month if year == last_date.year else 12
            for month in range(max_month, 0, -1):
                month_start = pd.Timestamp(year, month, 1)
                month_end = min(month_start + pd.offsets.MonthEnd(0), last_date)
                writer.writerow(summary_row(month_start.strftime("%B").upper(), selected, portfolio, spy, month_start, month_end))
                dates = selected.loc[
                    (selected["entry_date"].dt.year == year)
                    & (selected["entry_date"].dt.month == month),
                    "entry_date",
                ].sort_values(ascending=False)
                for date in dates:
                    date = pd.Timestamp(date)
                    writer.writerows(detail_rows(groups[date], selected_ids[date], profit, spy, metric_cache))
                    processed += 1
                    if processed % 100 == 0:
                        print(f"Trade-log days: {processed}/{len(selected)}", flush=True)
            if year != START.year:
                writer.writerow([])
    print(f"Selected OOS trades: {len(selected)}", flush=True)
    print(f"Overlapping duplicate signals: {int(selected['overlap_count'].sum())}", flush=True)
    print(f"Wrote {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
