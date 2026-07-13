from __future__ import annotations

import csv
from pathlib import Path
import re
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import build_69etf_min30_cagr_projection_yearly_cagr_selection as cagrmod
import build_69etf_min60_cagr_projection_no_timar_full_and_yearly as min60
import build_leverage_etfs_combos_same_layout_new_branches as engine


BRANCH_SOURCE = ROOT / "69etf_direct_min60_is_cagr_projection_no_timar_branch_list.csv"
LEV_VOLUME_SOURCE = ROOT / "leverage_etfs_pre2015_is40_avgvol20.csv"
NONLEV_VOLUME_SOURCE = ROOT / "nonleveraged_noninverse_etfs_pre2015_is40_isvol3m.csv"
OUTPUT = ROOT / "New Smaller Systems - ETF Min60 CAGR Projection Trade Log Exact Columns.csv"

START = pd.Timestamp("2020-01-01")
END = pd.Timestamp("2026-12-31")
CONDITION_RE = re.compile(r"^(\d+)d RSI ([A-Z]+) LT(\d+)$")

HEADERS = [
    "Date",
    "Condition",
    "Daily \nNon-Overlapping\nTrades",
    "Selection",
    "Overlapping \nTrades",
    "Exit Used",
    "IS Last 20D Avg Volume",
    "OOS Last 20D Avg Volume",
    "Buy Date",
    "Sell Date",
    "Profit %",
    "Brian's\nCAGR % Projection",
    "SPY Profit %",
    "Profit $",
    "TIMAR1",
    "Max DD %",
    "SPY Max DD",
    "Win %",
    "Brian's\nTime In Market %",
    "MB \nTime In Market %",
    "Time In Cash%",
    "Total Trades",
    "AVG Holding Period",
    "Max Holding Period",
    "CAGR %",
    "Trade EFF x CAGR 100%",
    "W% x AVG\nP&L%\n(Trade Eff)",
    "AVG P&L %",
    "Return / Drawdown (CALMAR)",
    "Reward to Risk Ratio",
    "Avg Winning Trade %",
]
WIDTH = len(HEADERS)


def number(value: object) -> float:
    text = str(value).replace("%", "").replace("$", "").replace(",", "").strip()
    return float(text) if text else 0.0


def clean(value: object) -> object:
    text = str(value).strip().lower()
    return "" if text in {"inf", "-inf", "infinity", "-infinity", "nan"} else value


def fmt_pct(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}%"


def fmt_money(value: float) -> str:
    return f"${value:,.0f}" if value >= 0 else f"-${abs(value):,.0f}"


def load_branch_source() -> pd.DataFrame:
    if not BRANCH_SOURCE.exists():
        raise RuntimeError(f"Missing branch source: {BRANCH_SOURCE}")
    frame = pd.read_csv(BRANCH_SOURCE, dtype=str, keep_default_na=False)
    frame = frame[frame["IS CAGR Projection"].map(number) >= 60.0].copy()
    frame = frame.drop_duplicates("Condition", keep="first")
    frame["_score"] = frame["IS CAGR Projection"].map(number)
    frame = frame.sort_values(["_score", "Condition"], ascending=[False, True]).drop(columns="_score")
    return frame.reset_index(drop=True)


def load_volume_map() -> dict[str, dict[str, str]]:
    frames = []
    if LEV_VOLUME_SOURCE.exists():
        frames.append(pd.read_csv(LEV_VOLUME_SOURCE, dtype=str, keep_default_na=False))
    if NONLEV_VOLUME_SOURCE.exists():
        frames.append(pd.read_csv(NONLEV_VOLUME_SOURCE, dtype=str, keep_default_na=False, skiprows=1))
    out: dict[str, dict[str, str]] = {}
    for frame in frames:
        if {"Ticker", "IS Last 20D Avg Volume", "OOS Last 20D Avg Volume"} <= set(frame.columns):
            for _, row in frame.iterrows():
                ticker = str(row["Ticker"]).strip().upper()
                if ticker:
                    out[ticker] = {
                        "IS Last 20D Avg Volume": str(row["IS Last 20D Avg Volume"]).strip(),
                        "OOS Last 20D Avg Volume": str(row["OOS Last 20D Avg Volume"]).strip(),
                    }
    return out


def parse_branches(frame: pd.DataFrame) -> list[tuple[str, int, int]]:
    branches = []
    for condition in frame["Condition"]:
        match = CONDITION_RE.fullmatch(str(condition).strip())
        if not match:
            raise RuntimeError(f"Bad condition format: {condition}")
        period, ticker, threshold = match.groups()
        branches.append((ticker, int(period), int(threshold)))
    return branches


def reorder_summary(old_row: list[object]) -> list[object]:
    row = [""] * WIDTH
    row[0] = old_row[0]
    row[1] = old_row[1]
    row[2] = old_row[2]
    row[3] = old_row[3]
    row[4] = old_row[4]
    row[8] = old_row[5]
    row[9] = old_row[6]
    row[10] = old_row[7]
    row[11] = old_row[21]
    row[12] = old_row[8]
    row[13] = old_row[9]
    row[14] = old_row[10]
    row[15] = old_row[11]
    row[16] = old_row[12]
    row[17] = old_row[13]
    row[18] = old_row[14]
    row[19] = old_row[15]
    row[20] = old_row[16]
    row[21] = old_row[17]
    row[22] = old_row[18]
    row[23] = old_row[19]
    row[24] = old_row[20]
    row[25] = old_row[22]
    row[26] = old_row[23]
    row[27] = old_row[24]
    row[28] = old_row[25]
    row[29] = old_row[26]
    row[30] = old_row[28]
    return [clean(value) for value in row]


def summary_row(
    label: str,
    selected: pd.DataFrame,
    portfolio,
    spy: pd.Series,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> list[object]:
    old = min60.summary_row(label, selected, portfolio, spy, start, end)
    return reorder_summary(old)


def spy_trade_pct(spy: pd.Series, entry: pd.Timestamp, exit_date: pd.Timestamp) -> str:
    dates = spy.index
    entry_pos = dates.searchsorted(entry, side="left")
    exit_pos = dates.searchsorted(exit_date, side="right") - 1
    if entry_pos >= len(dates) or exit_pos < 0 or exit_pos < entry_pos:
        return ""
    start_price = float(spy.iloc[entry_pos])
    end_price = float(spy.iloc[exit_pos])
    if start_price == 0:
        return ""
    return fmt_pct((end_price / start_price - 1.0) * 100.0)


def detail_row(
    trade: pd.Series,
    branch_metrics: dict[str, dict[str, object]],
    volume_map: dict[str, dict[str, str]],
    spy: pd.Series,
) -> list[object]:
    entry = pd.Timestamp(trade["entry_date"]).normalize()
    exit_date = pd.Timestamp(trade["exit_date"]).normalize()
    condition = str(trade["condition"])
    match = CONDITION_RE.fullmatch(condition)
    ticker = match.group(2) if match else ""
    metrics = branch_metrics.get(condition, {})
    volumes = volume_map.get(ticker, {})
    profit_pct = float(trade["pnl_pct"])
    holding_days = max(1, (exit_date - entry).days)
    exit_reason = str(trade.get("exit_reason", "")).strip().upper()
    exit_used = exit_reason if exit_reason in {"QS", "RSI"} else "Open"

    row = [""] * WIDTH
    row[0] = engine.fmt_trade_date(entry)
    row[1] = condition
    row[2] = "1 Buy"
    row[3] = "CAGR Pro/S"
    row[4] = int(trade.get("overlap_count", 0))
    row[5] = exit_used
    row[6] = volumes.get("IS Last 20D Avg Volume", "")
    row[7] = volumes.get("OOS Last 20D Avg Volume", "")
    row[8] = engine.fmt_trade_date(entry)
    row[9] = engine.fmt_trade_date(exit_date)
    row[10] = fmt_pct(profit_pct)
    row[11] = metrics.get("IS CAGR Projection", "")
    row[12] = spy_trade_pct(spy, entry, exit_date)
    row[13] = fmt_money(float(trade["pnl_dollar"]))
    row[14] = metrics.get("IS TIMAR1", "")
    row[15] = metrics.get("IS Max DD %", "")
    row[17] = "100.0%" if profit_pct > 0 else "0.0%"
    row[21] = 1
    row[22] = holding_days
    row[23] = holding_days
    row[24] = fmt_pct(profit_pct)
    row[26] = fmt_pct(profit_pct if profit_pct > 0 else 0.0)
    row[27] = fmt_pct(profit_pct)
    row[30] = fmt_pct(profit_pct) if profit_pct > 0 else ""
    return [clean(value) for value in row]


def main() -> int:
    branch_frame = load_branch_source()
    volume_map = load_volume_map()
    branches = parse_branches(branch_frame)
    scores = dict(zip(branch_frame["Condition"], branch_frame["IS CAGR Projection"].map(number)))

    print(f"ETF system: IS CAGR Projection 60%+ | branches={len(branch_frame)}", flush=True)
    print("Replaying branches and selecting 1 trade per day by highest IS CAGR Projection.", flush=True)
    raw, curves, trades = cagrmod.load_with_progress_parallel(branches)
    raw["entry_date"] = pd.to_datetime(raw["entry_date"]).dt.normalize()
    raw["exit_date"] = pd.to_datetime(raw["exit_date"]).dt.normalize()
    raw = raw[raw["entry_date"].between(START, END)].copy()

    selected = cagrmod.choose_by_cagr_projection(raw, scores)
    overlap = raw.groupby("entry_date").size().sub(1)
    selected["overlap_count"] = selected["entry_date"].map(overlap).fillna(0).astype(int)

    used = set(selected["condition"])
    curves = {key: value for key, value in curves.items() if key in used}
    trades = {key: value for key, value in trades.items() if key in used}
    portfolio = engine.build_portfolio("ETF Min60 CAGR Projection", selected, curves, trades)
    spy = engine.opt.load_spy_benchmark()
    last_date = min(pd.Timestamp(portfolio[0].index[-1]), END)
    branch_metrics = branch_frame.set_index("Condition").to_dict(orient="index")

    title = (
        "Long-Leverage + Non-Leveraged ETFs\n\n"
        "IS CAGR Projection 60%+\n"
        "CAGR Projection Selection\n\n"
        "QS/RSI Exit | No MA | Minimum 40 IS Trades\n\n"
        f"1 Trade Per Day | {len(selected)} Unique Trades | {len(branch_frame)} Unique Branches\n\n"
        f"Actually Traded Branches: {selected['condition'].nunique()}\n\n"
        f"Overlapping Signals Counted: {int(selected['overlap_count'].sum()):,}\n\n"
        "$100k Fixed Total Capital per selected trade"
    )
    rows: list[list[object]] = [[title] + [""] * (WIDTH - 1), HEADERS]
    rows.append(summary_row("2020-2026", selected, portfolio, spy, START, last_date))

    for year in range(last_date.year, START.year - 1, -1):
        year_start = pd.Timestamp(year, 1, 1)
        year_end = min(pd.Timestamp(year, 12, 31), last_date)
        rows.append(summary_row(str(year), selected, portfolio, spy, year_start, year_end))
        max_month = year_end.month if year == last_date.year else 12
        for month in range(max_month, 0, -1):
            month_start = pd.Timestamp(year, month, 1)
            month_end = min(month_start + pd.offsets.MonthEnd(0), last_date)
            rows.append(summary_row(month_start.strftime("%B").upper(), selected, portfolio, spy, month_start, month_end))
            dates = selected.loc[
                (selected["entry_date"].dt.year == year)
                & (selected["entry_date"].dt.month == month),
                "entry_date",
            ].sort_values(ascending=False)
            for dt in dates:
                trade = selected[selected["entry_date"].eq(dt)].iloc[0]
                rows.append(detail_row(trade, branch_metrics, volume_map, spy))
        if year != START.year:
            rows.append([""] * WIDTH)

    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle).writerows(rows)

    print(f"Selected trades: {len(selected)}", flush=True)
    print(f"Actually traded branches: {selected['condition'].nunique()}", flush=True)
    print(f"Overlapping duplicate signals: {int(selected['overlap_count'].sum())}", flush=True)
    print(f"Wrote {OUTPUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
