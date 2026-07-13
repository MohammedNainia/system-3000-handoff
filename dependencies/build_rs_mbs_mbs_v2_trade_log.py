from __future__ import annotations

import csv
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import build_long_543_trades_yearly_by_maxdd_class as report
import build_long_tickers_summary_with_noncorrelated as longmod


SOURCE = ROOT / "New Smaller Systems - Stats W_WO DD no metrics.csv"
OUTPUT = ROOT / "New Smaller Systems - All IS Priority Selectors Trade Log.csv"
START = pd.Timestamp("2020-01-01")
END = pd.Timestamp("2026-12-31")
IS_END = pd.Timestamp("2019-12-31")
CONDITION_RE = re.compile(r"^(\d+)d RSI ([A-Z]+) LT(\d+)$")
SELECTIONS = (
    "R/S", "MB/S", "MB/S V2", "P/S", "P/S V2", "DD/S",
    "TE/S", "CAGR/S", "CAGR PROJ/S", "TIMAR1/S", "WIN/S",
)


def parse_date(value: str) -> pd.Timestamp:
    return pd.to_datetime(value.strip().split(" ", 1)[1], format="%m-%d-%y")


def format_date(value: pd.Timestamp) -> str:
    return f"{value.strftime('%a')} {value.month}-{value.day}-{value.strftime('%y')}"


def format_money(value: float) -> str:
    return f"${value:,.0f}" if value >= 0 else f"-${abs(value):,.0f}"


def load_source_groups() -> list[tuple[pd.Timestamp, pd.DataFrame]]:
    raw = pd.read_csv(SOURCE, header=None, dtype=str, keep_default_na=False)
    records = []
    order = 0
    for _, row in raw.iterrows():
        condition = row.iloc[2].strip()
        if not CONDITION_RE.match(condition):
            continue
        entry = parse_date(row.iloc[8])
        if entry < START or entry > END:
            continue
        records.append(
            {
                "condition": condition,
                "entry_date": entry,
                "exit_date": parse_date(row.iloc[9]),
                "pnl_pct": float(row.iloc[10].replace("%", "").replace(",", "")),
                "pnl_dollar": float(row.iloc[11].replace("$", "").replace(",", "").replace("-", "-")),
                "source_order": order,
            }
        )
        order += 1
    frame = pd.DataFrame(records)
    groups = [(pd.Timestamp(dt), grp.sort_values("source_order").reset_index(drop=True)) for dt, grp in frame.groupby("entry_date", sort=True)]
    return groups


def build_branch_context():
    random_selected, curves, trades_by_component = report.build_final_selected_and_components()
    contexts = {}
    for component, trades in trades_by_component.items():
        condition = component.split(" | ", 1)[1]
        curve = curves[component].sort_index().astype(float)
        frame = trades.reset_index(drop=True).copy()
        frame["entry_date"] = pd.to_datetime(frame["entry_date"]).dt.normalize()
        frame["exit_date"] = pd.to_datetime(frame["exit_date"]).dt.normalize()
        system_name = str(frame.iloc[0]["system_name"])

        active = pd.Series(0, index=curve.index, dtype=float)
        for _, trade in frame.iterrows():
            active.loc[(active.index >= trade["entry_date"]) & (active.index <= trade["exit_date"])] = 1.0
        contexts[condition] = {
            "component": component,
            "curve": curve,
            "trades": frame,
            "active_cumsum": active.cumsum(),
            "system_name": system_name,
        }
    return contexts, curves, trades_by_component, random_selected


def supplement_missing_dates(groups, contexts, random_selected):
    existing_dates = {dt for dt, _group in groups}
    random_selected = random_selected.copy()
    random_selected["entry_date"] = pd.to_datetime(random_selected["entry_date"]).dt.normalize()
    expected = random_selected[
        (random_selected["entry_date"] >= START) & (random_selected["entry_date"] <= END)
    ]
    next_order = max(int(group["source_order"].max()) for _dt, group in groups) + 1
    for dt in sorted(set(expected["entry_date"]) - existing_dates):
        preferred = str(expected.loc[expected["entry_date"] == dt, "raw_condition"].iloc[0])
        records = []
        for condition, context in contexts.items():
            matches = context["trades"][context["trades"]["entry_date"] == dt]
            for _, trade in matches.iterrows():
                records.append(
                    {
                        "condition": condition,
                        "entry_date": dt,
                        "exit_date": pd.Timestamp(trade["exit_date"]),
                        "pnl_pct": float(trade["pnl_pct"]),
                        "pnl_dollar": float(trade["pnl_dollar"]),
                        "source_order": next_order,
                        "preferred": condition == preferred,
                    }
                )
                next_order += 1
        if not records:
            raise RuntimeError(f"No underlying triggers found for missing date {dt.date()}")
        frame = pd.DataFrame(records).sort_values(
            ["preferred", "source_order"], ascending=[False, True]
        ).drop(columns="preferred").reset_index(drop=True)
        groups.append((pd.Timestamp(dt), frame))
    groups.sort(key=lambda item: item[0])


def rank_metrics(context: dict, cutoff: pd.Timestamp) -> tuple[float, float]:
    curve = context["curve"]
    eligible = curve[curve.index <= cutoff]
    if len(eligible) < 2:
        return 0.0, -float("inf")
    active_sum = context["active_cumsum"].reindex(eligible.index).iloc[-1]
    tim = float(active_sum) / len(eligible) * 100.0
    start_value = 100_000.0 + float(eligible.iloc[0])
    end_value = 100_000.0 + float(eligible.iloc[-1])
    years = max((eligible.index[-1] - eligible.index[0]).days / 365.25, 1.0 / 365.25)
    cagr = ((end_value / start_value) ** (1.0 / years) - 1.0) * 100.0 if start_value > 0 and end_value > 0 else -float("inf")
    return tim, cagr


def profit_metric(context: dict, cutoff: pd.Timestamp) -> float:
    curve = context["curve"]
    eligible = curve[curve.index <= cutoff]
    if len(eligible) < 2:
        return -float("inf")
    start_pnl = float(eligible.iloc[0])
    end_pnl = float(eligible.iloc[-1])
    return (end_pnl - start_pnl) / 100_000.0 * 100.0


def max_dd_metric(context: dict, cutoff: pd.Timestamp) -> float:
    curve = context["curve"]
    eligible = curve[curve.index <= cutoff]
    if len(eligible) < 2:
        return float("inf")
    equity = 100_000.0 + eligible
    drawdown = (equity / equity.cummax() - 1.0) * 100.0
    return abs(float(drawdown.min()))


def fixed_is_selector_metrics(context: dict, spy: pd.Series) -> dict[str, float]:
    curve = context["curve"].sort_index()
    equity = (100_000.0 + curve).rename("Branch")
    active = context["active_cumsum"].diff().fillna(context["active_cumsum"].iloc[0])
    invested = active.clip(lower=0.0, upper=1.0) * 100.0
    start = pd.Timestamp(equity.index[0])
    end = min(IS_END, pd.Timestamp(equity.index[-1]))
    metrics = longmod.summarize_system_slice_full(
        "IS", equity, invested, context["trades"], spy, start, end
    )
    if metrics is None:
        return {name: -float("inf") for name in ("trade_eff", "cagr", "projection", "timar1", "win")}
    return {
        "trade_eff": report.pct_number(metrics["W% x PL%\n(Trade Eff)"]),
        "cagr": report.pct_number(metrics["CAGR %"]),
        "projection": report.pct_number(metrics["CAGR % Projection"]),
        "timar1": float(metrics["TIMAR1"]) if str(metrics["TIMAR1"]).strip() else -float("inf"),
        "win": report.pct_number(metrics["Win %"]),
    }


def attach_trade_ids(groups, contexts):
    lookup = {}
    for condition, context in contexts.items():
        for idx, trade in context["trades"].iterrows():
            key = (condition, pd.Timestamp(trade["entry_date"]), pd.Timestamp(trade["exit_date"]))
            lookup[key] = f"{context['system_name']}__{context['component']}__{idx}"
    for _dt, group in groups:
        ids = []
        for _, row in group.iterrows():
            key = (row["condition"], row["entry_date"], row["exit_date"])
            trade_id = lookup.get(key)
            if trade_id is None:
                same_entry = [k for k in lookup if k[0] == row["condition"] and k[1] == row["entry_date"]]
                if len(same_entry) != 1:
                    raise KeyError(f"Could not map trade: {key}")
                trade_id = lookup[same_entry[0]]
            ids.append(trade_id)
        group["trade_id"] = ids


def choose_rows(groups, contexts):
    spy = longmod.opt.load_spy_benchmark()
    fixed = {condition: rank_metrics(context, IS_END) for condition, context in contexts.items()}
    fixed_profit = {
        condition: profit_metric(context, IS_END) for condition, context in contexts.items()
    }
    fixed_max_dd = {
        condition: max_dd_metric(context, IS_END) for condition, context in contexts.items()
    }
    fixed_selectors = {
        condition: fixed_is_selector_metrics(context, spy)
        for condition, context in contexts.items()
    }
    selected = {name: [] for name in SELECTIONS}
    daily = []
    for dt, group in groups:
        random_row = group.iloc[0]
        mb_row = max(
            (row for _, row in group.iterrows()),
            key=lambda row: (*fixed[row["condition"]], -int(row["source_order"])),
        )
        rolling = {
            row["condition"]: rank_metrics(contexts[row["condition"]], dt - pd.Timedelta(days=1))
            for _, row in group.iterrows()
        }
        v2_row = max(
            (row for _, row in group.iterrows()),
            key=lambda row: (*rolling[row["condition"]], -int(row["source_order"])),
        )
        profit_row = max(
            (row for _, row in group.iterrows()),
            key=lambda row: (fixed_profit[row["condition"]], -int(row["source_order"])),
        )
        rolling_profit = {
            row["condition"]: profit_metric(
                contexts[row["condition"]], dt - pd.Timedelta(days=1)
            )
            for _, row in group.iterrows()
        }
        profit_v2_row = max(
            (row for _, row in group.iterrows()),
            key=lambda row: (
                rolling_profit[row["condition"]],
                -int(row["source_order"]),
            ),
        )
        dd_row = min(
            (row for _, row in group.iterrows()),
            key=lambda row: (
                fixed_max_dd[row["condition"]],
                int(row["source_order"]),
            ),
        )
        selector_rows = {}
        selector_fields = {
            "TE/S": "trade_eff",
            "CAGR/S": "cagr",
            "CAGR PROJ/S": "projection",
            "TIMAR1/S": "timar1",
            "WIN/S": "win",
        }
        for selector_name, field in selector_fields.items():
            selector_rows[selector_name] = max(
                (row for _, row in group.iterrows()),
                key=lambda row: (
                    fixed_selectors[row["condition"]][field],
                    -int(row["source_order"]),
                ),
            )
        choices = {
            "R/S": random_row,
            "MB/S": mb_row,
            "MB/S V2": v2_row,
            "P/S": profit_row,
            "P/S V2": profit_v2_row,
            "DD/S": dd_row,
            **selector_rows,
        }
        for selection, row in choices.items():
            item = row.to_dict()
            item["selection"] = selection
            item["dup_count"] = len(group) - 1
            selected[selection].append(item)
            daily.append(item)
    return {name: pd.DataFrame(rows) for name, rows in selected.items()}, daily


def portfolio_selected(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[["trade_id"]].copy()


def metric_values(metrics: dict[str, object], trade_count: int) -> list[object]:
    values = [
        metrics["TIMAR1"], metrics["Max DD %"], metrics["SPY Max DD"],
        metrics["Time In Market %"], metrics["Time In Cash%"], trade_count,
        metrics["AVG Holding Period"], metrics["Max Holding Period"], metrics["CAGR %"],
        metrics["CAGR % Projection"], metrics["Return $"], metrics["SPY Profit %"],
        metrics["Trade EFF x CAGR 100%"], metrics["W% x PL%\n(Trade Eff)"],
        metrics["Win %"], metrics["AVG P&L %"], metrics["Return / Drawdown (CALMAR)"],
        metrics["Reward to Risk Ratio"], metrics["Average Profit Per Trade %"],
        metrics["Avg Winning Trade %"], metrics["Profit %"],
    ]
    return [report.clean(value) for value in values]


def summary_row(label: str, selection: str, frame: pd.DataFrame, portfolio, spy, start, end) -> list[object]:
    equity, trades, invested = portfolio
    dates = pd.to_datetime(frame["entry_date"])
    count = int(((dates >= start) & (dates <= end)).sum())
    metrics = longmod.summarize_system_slice_full(label, equity, invested, trades, spy, start, end)
    row = [""] * 33
    row[1] = label
    row[5] = f"{count} Buys"
    row[6] = selection
    if metrics is not None:
        row[12:33] = metric_values(metrics, count)
    return row


def trade_row(item: dict) -> list[object]:
    row = [""] * 33
    row[1] = format_date(pd.Timestamp(item["entry_date"]))
    row[2] = item["condition"]
    row[6] = item["selection"]
    row[7] = int(item["dup_count"])
    row[8] = format_date(pd.Timestamp(item["entry_date"]))
    row[9] = format_date(pd.Timestamp(item["exit_date"]))
    row[10] = f"{float(item['pnl_pct']):.2f}%"
    row[11] = format_money(float(item["pnl_dollar"]))
    return row


def main() -> int:
    groups = load_source_groups()
    contexts, curves, trades_by_component, random_selected = build_branch_context()
    supplement_missing_dates(groups, contexts, random_selected)
    attach_trade_ids(groups, contexts)
    selections, _daily = choose_rows(groups, contexts)
    portfolios = {
        name: longmod.build_portfolio(name, portfolio_selected(frame), curves, trades_by_component)
        for name, frame in selections.items()
    }
    spy = longmod.opt.load_spy_benchmark()

    rows = [[""] * 33 for _ in range(3)]
    rows[0][1] = "All IS Priority Selectors Trade Log\n1 Trade Per Day | No Duplicate Rows"
    rows[2] = [
        "", "Date", "Condition", "IS AVG 20D Vol", "OOS AVG 20D Vol",
        "Daily \nNon-Overlapping\nTrades", "Selection", "Dup Trades", "Buy Date", "Sell Date",
        "Profit %", "Profit $", "TIMAR1", "Max DD %", "SPY Max DD", "Time In Market %",
        "Time In Cash%", "Total Trades", "AVG Holding Period", "Max Holding Period", "CAGR %",
        "CAGR % Projection", "Return $", "SPY Profit %", "Trade EFF x CAGR 100%",
        "W% x PL%\n(Trade Eff)", "Win %", "AVG P&L %", "Return / Drawdown (CALMAR)",
        "Reward to Risk Ratio", "Average Profit Per Trade %", "Avg Winning Trade %", "Profit %",
    ]

    for year in range(END.year, START.year - 1, -1):
        year_start = pd.Timestamp(year, 1, 1)
        year_end = min(pd.Timestamp(year, 12, 31), pd.Timestamp("2026-06-16")) if year == 2026 else pd.Timestamp(year, 12, 31)
        for selection in SELECTIONS:
            rows.append(summary_row(str(year), selection, selections[selection], portfolios[selection], spy, year_start, year_end))

        max_month = 6 if year == 2026 else 12
        for month in range(max_month, 0, -1):
            month_start = pd.Timestamp(year, month, 1)
            month_end = min(month_start + pd.offsets.MonthEnd(0), pd.Timestamp("2026-06-16"))
            for selection in SELECTIONS:
                rows.append(summary_row(month_start.strftime("%B").upper(), selection, selections[selection], portfolios[selection], spy, month_start, month_end))
            date_groups = [(dt, grp) for dt, grp in groups if dt.year == year and dt.month == month]
            for dt, _group in sorted(date_groups, key=lambda pair: pair[0], reverse=True):
                for selection in SELECTIONS:
                    item = selections[selection].loc[selections[selection]["entry_date"] == dt].iloc[0].to_dict()
                    rows.append(trade_row(item))

    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle).writerows(rows)

    print(f"Trigger dates: {len(groups)}")
    print(f"Trade rows: {len(groups) * len(SELECTIONS)}")
    for selection in SELECTIONS:
        changed = sum(
            selections[selection].iloc[i]["condition"] != selections["R/S"].iloc[i]["condition"]
            for i in range(len(groups))
        )
        print(f"{selection}: {changed} selections differ from R/S")
    print(f"Wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
