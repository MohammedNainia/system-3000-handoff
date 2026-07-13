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
import build_selected_stocks_min50_cagr_projection_full_and_yearly as stock50


BRANCH_SOURCE = ROOT / "selected_stocks_min50_is_cagr_projection_branch_list.csv"
VOLUME_SOURCE = ROOT / "stocks_txt_pre2015_oosvol10m_is40_qs_rsi_no_ma.csv"
OUTPUT = ROOT / "Selected Stocks - CAGR TIMAR Systems Trade Log Year Month Day.csv"
START = pd.Timestamp("2020-01-01")
END = pd.Timestamp("2026-12-31")
EXTRA_COLUMNS = ["Exit Used", "IS Last 20D Avg Volume", "OOS Last 20D Avg Volume"]
WIDTH = 29 + len(EXTRA_COLUMNS)
CONDITION_RE = re.compile(r"^(\d+)d RSI ([A-Z]+) LT(\d+)$")

SYSTEMS = [
    {
        "title": "IS CAGR Projection 70%+ | IS TIMAR1 10+\nCAGR Projection Selection",
        "selector": "IS CAGR Projection 70%+ | IS TIMAR1 10+",
        "min_cagr_projection": 70.0,
        "min_timar1": 10.0,
    },
    {
        "title": "IS CAGR Projection 90%+ | IS TIMAR1 5+\nCAGR Projection Selection",
        "selector": "IS CAGR Projection 90%+ | IS TIMAR1 5+",
        "min_cagr_projection": 90.0,
        "min_timar1": 5.0,
    },
    {
        "title": "IS CAGR Projection 100%+ | IS TIMAR1 5+\nCAGR Projection Selection",
        "selector": "IS CAGR Projection 100%+ | IS TIMAR1 5+",
        "min_cagr_projection": 100.0,
        "min_timar1": 5.0,
    },
]

COMBINED_SYSTEM = {
    "title": "Combined System\nAll 3 CAGR/TIMAR Stock Systems\nCAGR Projection Selection",
    "selector": "Combined: 70%+ TIMAR10 OR 90%+ TIMAR5 OR 100%+ TIMAR5",
}


def number(value: object) -> float:
    text = str(value).replace("%", "").replace("$", "").replace(",", "").strip()
    return float(text) if text else 0.0


def clean(value: object) -> object:
    text = str(value).strip().lower()
    return "" if text in {"inf", "-inf", "infinity", "-infinity", "nan"} else value


def fmt_pct(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}%"


def fmt_money(value: float) -> str:
    if value >= 0:
        return f"${value:,.0f}"
    return f"-${abs(value):,.0f}"


def load_branch_source() -> pd.DataFrame:
    if not BRANCH_SOURCE.exists():
        print("Base stock branch list not found; building it from the Min50 stock script.", flush=True)
        return stock50.build_branch_list()
    frame = pd.read_csv(BRANCH_SOURCE, dtype=str, keep_default_na=False)
    if frame.empty:
        raise RuntimeError(f"{BRANCH_SOURCE} is empty")
    return frame


def load_volume_map() -> dict[str, dict[str, str]]:
    if not VOLUME_SOURCE.exists():
        print(f"Volume source not found: {VOLUME_SOURCE}; volume columns will be blank.", flush=True)
        return {}
    frame = pd.read_csv(VOLUME_SOURCE, dtype=str, keep_default_na=False)
    needed = {"Ticker", "IS Last 20D Avg Volume", "OOS Last 20D Avg Volume"}
    missing = needed - set(frame.columns)
    if missing:
        print(f"Volume source missing columns {sorted(missing)}; volume columns will be blank.", flush=True)
        return {}
    return frame.set_index("Ticker")[["IS Last 20D Avg Volume", "OOS Last 20D Avg Volume"]].to_dict(orient="index")


def filter_system_branches(source: pd.DataFrame, min_cagr_projection: float, min_timar1: float) -> pd.DataFrame:
    frame = source.copy()
    frame["_cagr_projection"] = frame["IS CAGR Projection"].map(number)
    frame["_timar1"] = frame["IS TIMAR1"].map(number)
    frame = frame[
        (frame["_cagr_projection"] >= min_cagr_projection)
        & (frame["_timar1"] >= min_timar1)
    ].copy()
    frame = frame.drop_duplicates("Condition", keep="first")
    frame = frame.sort_values(
        ["_cagr_projection", "_timar1", "Condition"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    return frame


def parse_branches(frame: pd.DataFrame) -> list[tuple[str, int, int]]:
    branches = []
    for condition in frame["Condition"]:
        match = CONDITION_RE.fullmatch(str(condition).strip())
        if not match:
            raise RuntimeError(f"Bad condition format: {condition}")
        period, ticker, threshold = match.groups()
        branches.append((ticker, int(period), int(threshold)))
    return branches


def summary_row(
    label: str,
    selector_label: str,
    selected: pd.DataFrame,
    portfolio,
    spy: pd.Series,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> list[object]:
    row = min60.summary_row(label, selected, portfolio, spy, start, end)
    mask = pd.to_datetime(selected["entry_date"]).between(start, end)
    row[3] = "CAGR Pro/S"
    row[4] = int(selected.loc[mask, "overlap_count"].sum()) if "overlap_count" in selected else 0
    row[7] = f"{number(row[9]) / 100_000.0 * 100.0:.1f}%" if row[9] else ""
    return [clean(value) for value in row[:29]] + [""] * len(EXTRA_COLUMNS)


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
    spy: pd.Series,
    volume_map: dict[str, dict[str, str]],
) -> list[object]:
    entry = pd.Timestamp(trade["entry_date"]).normalize()
    exit_date = pd.Timestamp(trade["exit_date"]).normalize()
    condition = str(trade["condition"])
    match = CONDITION_RE.fullmatch(condition)
    ticker = match.group(2) if match else ""
    metrics = branch_metrics.get(condition, {})
    volumes = volume_map.get(ticker, {})
    holding_days = max(1, (exit_date - entry).days)
    profit_pct = float(trade["pnl_pct"])
    raw_reason = str(trade.get("exit_reason", "")).strip().upper()
    exit_used = raw_reason if raw_reason in {"QS", "RSI"} else "Open"

    row = [""] * WIDTH
    row[0] = engine.fmt_trade_date(entry)
    row[1] = condition
    row[2] = "1 Buy"
    row[3] = "CAGR Pro/S"
    row[4] = int(trade.get("overlap_count", 0))
    row[5] = engine.fmt_trade_date(entry)
    row[6] = engine.fmt_trade_date(exit_date)
    row[7] = fmt_pct(profit_pct)
    row[8] = spy_trade_pct(spy, entry, exit_date)
    row[9] = fmt_money(float(trade["pnl_dollar"]))
    row[10] = metrics.get("IS TIMAR1", "")
    row[11] = metrics.get("IS Max DD %", "")
    row[13] = "100.0%" if profit_pct > 0 else "0.0%"
    row[17] = 1
    row[18] = holding_days
    row[19] = holding_days
    row[20] = fmt_pct(profit_pct)
    row[21] = metrics.get("IS CAGR Projection", "")
    row[23] = fmt_pct(profit_pct if profit_pct > 0 else 0.0)
    row[24] = fmt_pct(profit_pct)
    row[27] = fmt_pct(profit_pct)
    row[28] = fmt_pct(profit_pct) if profit_pct > 0 else ""
    row[29] = exit_used
    row[30] = volumes.get("IS Last 20D Avg Volume", "")
    row[31] = volumes.get("OOS Last 20D Avg Volume", "")
    return [clean(value) for value in row]


def build_system(
    system: dict[str, object],
    branch_frame: pd.DataFrame,
    raw_all: pd.DataFrame,
    curves_all: dict[str, pd.Series],
    trades_all: dict[str, pd.DataFrame],
    spy: pd.Series,
    volume_map: dict[str, dict[str, str]],
) -> list[list[object]]:
    if branch_frame.empty:
        return [[str(system["title"])], ["NO BRANCHES PASSED"], [""] * WIDTH]

    conditions = set(branch_frame["Condition"])
    scores = dict(zip(branch_frame["Condition"], branch_frame["IS CAGR Projection"].map(number)))
    raw = raw_all[raw_all["condition"].isin(conditions)].copy()
    raw = raw[raw["entry_date"].between(START, END)].copy()
    selected = cagrmod.choose_by_cagr_projection(raw, scores)
    overlap = raw.groupby("entry_date").size().sub(1)
    selected["overlap_count"] = selected["entry_date"].map(overlap).fillna(0).astype(int)

    used = set(selected["condition"])
    curves = {key: value for key, value in curves_all.items() if key in used}
    trades = {key: value for key, value in trades_all.items() if key in used}
    portfolio = engine.build_portfolio(str(system["selector"]), selected, curves, trades)
    last_date = min(pd.Timestamp(portfolio[0].index[-1]), END)
    branch_metrics = branch_frame.set_index("Condition").to_dict(orient="index")

    title = (
        f"{system['title']}\n\n"
        "Selected Stocks | QS/RSI Exit | No MA | Minimum 40 IS Trades\n\n"
        f"1 Trade Per Day | {len(selected)} Unique Trades | {len(branch_frame)} Unique Branches\n\n"
        f"Actually Traded Branches: {selected['condition'].nunique()}\n\n"
        f"Overlapping Signals Counted: {int(selected['overlap_count'].sum()):,}\n\n"
        "$100k Fixed Total Capital per selected trade\n"
        "Selection: Highest IS CAGR Projection"
    )
    rows: list[list[object]] = [[title] + [""] * (WIDTH - 1), min60.header_row() + EXTRA_COLUMNS]
    rows.append(summary_row("2020-2026", str(system["selector"]), selected, portfolio, spy, START, last_date))

    for year in range(last_date.year, START.year - 1, -1):
        year_start = pd.Timestamp(year, 1, 1)
        year_end = min(pd.Timestamp(year, 12, 31), last_date)
        rows.append(summary_row(str(year), str(system["selector"]), selected, portfolio, spy, year_start, year_end))
        max_month = year_end.month if year == last_date.year else 12
        for month in range(max_month, 0, -1):
            month_start = pd.Timestamp(year, month, 1)
            month_end = min(month_start + pd.offsets.MonthEnd(0), last_date)
            rows.append(summary_row(month_start.strftime("%B").upper(), str(system["selector"]), selected, portfolio, spy, month_start, month_end))
            dates = selected.loc[
                (selected["entry_date"].dt.year == year)
                & (selected["entry_date"].dt.month == month),
                "entry_date",
            ].sort_values(ascending=False)
            for dt in dates:
                trade = selected[selected["entry_date"].eq(dt)].iloc[0]
                rows.append(detail_row(trade, branch_metrics, spy, volume_map))
        if year != START.year:
            rows.append([""] * WIDTH)

    rows.append([""] * WIDTH)
    print(
        f"[{system['selector']}] branches={len(branch_frame)} | trades={len(selected)} | "
        f"traded branches={selected['condition'].nunique()} | overlaps={int(selected['overlap_count'].sum()):,}",
        flush=True,
    )
    return rows


def main() -> int:
    source = load_branch_source()
    all_system_frames = [
        filter_system_branches(source, float(system["min_cagr_projection"]), float(system["min_timar1"]))
        for system in SYSTEMS
    ]
    union_conditions = list(dict.fromkeys(pd.concat(all_system_frames, ignore_index=True)["Condition"].tolist()))
    union_frame = source[source["Condition"].isin(union_conditions)].drop_duplicates("Condition", keep="first")
    branches = parse_branches(union_frame)
    print(f"Unique branches across all 3 systems: {len(branches)}", flush=True)
    print("Replaying branch trades once, then building each system from that cache.", flush=True)
    raw_all, curves_all, trades_all = cagrmod.load_with_progress_parallel(branches)
    raw_all["entry_date"] = pd.to_datetime(raw_all["entry_date"]).dt.normalize()
    raw_all["exit_date"] = pd.to_datetime(raw_all["exit_date"]).dt.normalize()
    raw_all = raw_all[raw_all["entry_date"].between(START, END)].copy()
    spy = engine.opt.load_spy_benchmark()
    volume_map = load_volume_map()

    rows: list[list[object]] = []
    combined_frame = (
        pd.concat(all_system_frames, ignore_index=True)
        .drop_duplicates("Condition", keep="first")
        .sort_values(["_cagr_projection", "_timar1", "Condition"], ascending=[False, False, True])
        .reset_index(drop=True)
    )
    rows.extend(build_system(COMBINED_SYSTEM, combined_frame, raw_all, curves_all, trades_all, spy, volume_map))
    for system, frame in zip(SYSTEMS, all_system_frames):
        rows.extend(build_system(system, frame, raw_all, curves_all, trades_all, spy, volume_map))

    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle).writerows(rows)
    print(f"Wrote {OUTPUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
