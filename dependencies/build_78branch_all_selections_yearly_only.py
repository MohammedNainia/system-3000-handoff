from __future__ import annotations

import csv
from pathlib import Path
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import build_leverage_etfs_combos_same_layout_new_branches as lev
import build_long_plus_maxdd_branches_trade_log as unionmod
import build_rs_mbs_mbs_v2_trade_log as selectors


LAYOUT_SOURCE = ROOT / "New Smaller Systems - R_S VS MB_S (1).csv"
OUTPUT = ROOT / "New Smaller Systems - R_S VS MB_S - 78 Branches Yearly Only.csv"
START = pd.Timestamp("2020-01-01")
END = pd.Timestamp("2026-12-31")
WIDTH = 31


def build_contexts(curves, trades_by_component):
    contexts = {}
    for condition, curve in curves.items():
        frame = trades_by_component[condition].reset_index(drop=True).copy()
        frame["entry_date"] = pd.to_datetime(frame["entry_date"]).dt.normalize()
        frame["exit_date"] = pd.to_datetime(frame["exit_date"]).dt.normalize()
        active = pd.Series(0.0, index=curve.index)
        for _, trade in frame.iterrows():
            active.loc[
                (active.index >= trade["entry_date"])
                & (active.index <= trade["exit_date"])
            ] = 1.0
        contexts[condition] = {
            "component": condition,
            "curve": curve.sort_index().astype(float),
            "trades": frame,
            "active_cumsum": active.cumsum(),
        }
    return contexts


def build_groups(raw):
    frame = raw.copy()
    frame["entry_date"] = pd.to_datetime(frame["entry_date"]).dt.normalize()
    frame["exit_date"] = pd.to_datetime(frame["exit_date"]).dt.normalize()
    frame = frame[(frame["entry_date"] >= START) & (frame["entry_date"] <= END)].copy()
    frame["source_order"] = frame["branch_rank"].astype(int)
    groups = []
    for dt, group in frame.groupby("entry_date", sort=True):
        group = group.sort_values(
            ["branch_rank", "exit_date", "condition"], kind="stable"
        ).reset_index(drop=True)
        groups.append((pd.Timestamp(dt), group))
    return groups


def clean(value: object) -> object:
    text = str(value).strip().lower()
    return "" if text in {"inf", "-inf", "infinity", "-infinity", "nan"} else value


def yearly_row(year, selection, selected, portfolio, spy):
    equity, trades, invested = portfolio
    start = pd.Timestamp(year, 1, 1)
    end = min(pd.Timestamp(year, 12, 31), pd.Timestamp(equity.index[-1]))
    dates = pd.to_datetime(selected["entry_date"])
    count = int(((dates >= start) & (dates <= end)).sum())
    metrics = lev.summarize_system_slice_full(
        str(year), equity, invested, trades, spy, start, end
    )
    row = [""] * WIDTH
    row[1] = str(year)
    row[3] = f"{count} Buys"
    row[4] = selection
    if metrics is None:
        row[16] = count
        return row

    row[9] = metrics["Profit %"]
    row[10] = metrics["Return $"]
    row[11] = metrics["TIMAR1"]
    row[12] = metrics["Max DD %"]
    row[13] = metrics["SPY Max DD"]
    row[14] = metrics["Time In Market %"]
    row[15] = metrics["Time In Cash%"]
    row[16] = count
    row[17] = metrics["AVG Holding Period"]
    row[18] = metrics["Max Holding Period"]
    row[19] = metrics["CAGR %"]
    row[20] = metrics["CAGR % Projection"]
    row[21] = metrics["Return $"]
    row[22] = metrics["SPY Profit %"]
    row[23] = metrics["Trade EFF x CAGR 100%"]
    row[24] = metrics["W% x PL%\n(Trade Eff)"]
    row[25] = metrics["Win %"]
    row[26] = metrics["AVG P&L %"]
    row[27] = metrics["Return / Drawdown (CALMAR)"]
    row[28] = metrics["Reward to Risk Ratio"]
    row[29] = metrics["Average Profit Per Trade %"]
    row[30] = metrics["Avg Winning Trade %"]
    return [clean(value) for value in row]


def main() -> int:
    branches, old_count, maxdd_count = unionmod.load_union_branches()
    raw, _first_trigger, curves, trades_by_component = lev.load_selected_branch_level(branches)
    groups = build_groups(raw)
    contexts = build_contexts(curves, trades_by_component)
    selected_by_method, _daily = selectors.choose_rows(groups, contexts)
    portfolios = {
        method: lev.build_portfolio(method, selected, curves, trades_by_component)
        for method, selected in selected_by_method.items()
    }
    spy = lev.opt.load_spy_benchmark()

    layout = pd.read_csv(LAYOUT_SOURCE, header=None, dtype=str, keep_default_na=False)
    rows = [[""] * WIDTH for _ in range(4)]
    rows[0][1] = "Long Leverage Yearly Selection Comparison"
    rows[1][1] = (
        "Long Leverage Only\n"
        "1 Trade Per Day\n"
        "11 Long ETFs\n"
        f"{len(groups)} Unique Trigger Days\n"
        f"{len(branches)} Unique Branches ({old_count} Previous + {len(branches) - old_count} New Max DD)\n"
        "Data Through 7-2-26\n"
        "Yearly Rows Only - No Months or Daily Trades"
    )
    rows[2] = layout.iloc[2].tolist()
    rows[3] = layout.iloc[3].tolist()

    last_year = min(END.year, pd.Timestamp(next(iter(portfolios.values()))[0].index[-1]).year)
    for year in range(last_year, START.year - 1, -1):
        for method in selectors.SELECTIONS:
            rows.append(
                yearly_row(
                    year,
                    method,
                    selected_by_method[method],
                    portfolios[method],
                    spy,
                )
            )
        if year != START.year:
            rows.extend([[""] * WIDTH, [""] * WIDTH])

    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle).writerows(rows)

    print(f"Previous branches: {old_count}")
    print(f"Max DD selections: {maxdd_count}")
    print(f"Unique branch union: {len(branches)}")
    print(f"Trigger dates: {len(groups)}")
    print(f"Selections: {len(selectors.SELECTIONS)}")
    print(f"Wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
