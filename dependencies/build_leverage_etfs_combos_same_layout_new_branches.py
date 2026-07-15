from __future__ import annotations

import csv
from pathlib import Path
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parent
MB_SCRIPTS = ROOT.parent / "Automation Code" / "MB Systems" / "matrix_bt" / "scripts"
if str(MB_SCRIPTS) not in sys.path:
    sys.path.append(str(MB_SCRIPTS))

import run_best1_single_level_lt_custom as opt  # type: ignore  # noqa: E402
from build_small_systems_combined_from_sheet import summarize_system_slice_full  # type: ignore  # noqa: E402
from run_selected_branch_portfolio import SelectedBranch  # type: ignore  # noqa: E402


OUTPUT = ROOT / "New Smaller Systems - Leverage ETFs Combos - New Long Branches.csv"
START_DATE = pd.Timestamp("2020-01-01")
END_DATE = pd.Timestamp("2026-12-31")
IS_END_DATE = pd.Timestamp("2019-12-31")
OOS_START_DATE = pd.Timestamp("2020-01-01")

LONG_BRANCHES: list[tuple[str, int, int]] = [
    ("TQQQ", 13, 33), ("TQQQ", 12, 32), ("TQQQ", 10, 29), ("TQQQ", 20, 38), ("TQQQ", 8, 27), ("TQQQ", 9, 28),
    ("UPRO", 19, 37), ("UPRO", 21, 38), ("UPRO", 20, 38), ("UPRO", 9, 27), ("UPRO", 9, 28), ("UPRO", 8, 27), ("UPRO", 11, 32),
    ("UDOW", 21, 38), ("UDOW", 19, 37), ("UDOW", 20, 38), ("UDOW", 10, 28),
    ("TECL", 14, 33), ("TECL", 17, 35), ("TECL", 13, 32), ("TECL", 12, 31), ("TECL", 20, 37), ("TECL", 18, 36), ("TECL", 8, 25),
    ("SSO", 12, 29), ("SSO", 13, 30), ("SSO", 11, 29), ("SSO", 8, 24), ("SSO", 7, 22), ("SSO", 9, 27),
    ("SOXL", 8, 27), ("SOXL", 10, 29), ("SOXL", 7, 24), ("SOXL", 15, 35), ("SOXL", 9, 29),
    ("QLD", 13, 30), ("QLD", 15, 32), ("QLD", 12, 30), ("QLD", 14, 31), ("QLD", 7, 23), ("QLD", 6, 20), ("QLD", 8, 25), ("QLD", 8, 27), ("QLD", 9, 27), ("QLD", 9, 28),
    ("TMF", 12, 31), ("TMF", 15, 34), ("TMF", 15, 33), ("TMF", 16, 34), ("TMF", 11, 30),
    ("TNA", 6, 21), ("TNA", 15, 35), ("TNA", 17, 36), ("TNA", 18, 37),
    ("AGQ", 20, 35), ("AGQ", 21, 34), ("AGQ", 17, 33), ("AGQ", 19, 34),
]

INVERSE_NL_BRANCHES: list[tuple[str, int, int]] = [
    ("PSQ", 10, 20), ("PSQ", 11, 21), ("PSQ", 12, 22),
    ("RWM", 9, 21), ("RWM", 8, 20), ("RWM", 9, 22),
]

INVERSE_L_BRANCHES: list[tuple[str, int, int]] = [
    ("SOXS", 5, 20), ("SQQQ", 9, 20), ("SPXU", 18, 29), ("TECS", 8, 18), ("TECS", 9, 20),
]

ALL_BRANCHES = LONG_BRANCHES + INVERSE_NL_BRANCHES + INVERSE_L_BRANCHES

SUMMARY_COLUMNS = [
    "Condition", "Sample", "Period Start", "Period End", "Exit", "TIMAR1", "Max DD %", "SPY Max DD",
    "Time In Market %", "Time In Cash%", "Total Correlated Trades", "Non Correlated Trades",
    "AVG Holding Period", "Max Holding Period", "CAGR %", "CAGR % Projection", "Return $", "SPY Profit %",
    "Trade EFF x CAGR 100%", "W% x AVG P&L%\n(Trade Eff)", "Win %", "AVG P&L %",
    "Return / Drawdown (CALMAR)", "Reward to Risk Ratio", "Average Profit Per Trade %", "Avg Winning Trade %", "Profit %",
]


def fmt_trade_date(dt: pd.Timestamp) -> str:
    return f"{dt.strftime('%a')} {dt.month}-{dt.day}-{dt.strftime('%y')}"


def month_name(dt: pd.Timestamp) -> str:
    return dt.strftime("%B").upper()


def fmt_money(value: object) -> str:
    num = float(value)
    if num >= 0:
        return f"${num:,.0f}"
    return f"-${abs(num):,.0f}"


def fmt_pct(value: object) -> str:
    return f"{float(value):.1f}%"


def build_branch(ticker: str, period: int, threshold: int) -> SelectedBranch:
    return SelectedBranch(
        ticker=ticker,
        condition=f"{period}d RSI {ticker} LT{threshold}",
        mode="lt",
        period=period,
        threshold=threshold,
        best_exit="rsi_or_qs",
        best_ma=None,
        best_ma_kind=None,
        best_ma_specs=None,
        best_ma_label="None",
    )


def classify_branch(condition: str) -> str:
    if any(f" RSI {ticker} " in f" {condition} " for ticker, _, _ in INVERSE_NL_BRANCHES):
        return "inverse_nl"
    if any(f" RSI {ticker} " in f" {condition} " for ticker, _, _ in INVERSE_L_BRANCHES):
        return "inverse_l"
    return "long"


def load_branch_trades(ticker: str, period: int, threshold: int, branch_rank: int) -> pd.DataFrame:
    branch = build_branch(ticker, period, threshold)
    df = opt.trim_to_start_date(opt.load_price_df(ticker))
    if df is None or df.empty:
        return pd.DataFrame()
    curve, trades_df = opt.replay_branch(branch, df, "rsi_or_qs")
    if curve is None or curve.empty or trades_df is None or trades_df.empty:
        return pd.DataFrame()
    out = trades_df.copy()
    out["entry_date"] = pd.to_datetime(out["entry_date"]).dt.normalize()
    out["exit_date"] = pd.to_datetime(out["exit_date"]).dt.normalize()
    out = out[(out["entry_date"] >= START_DATE) & (out["entry_date"] <= END_DATE)].copy()
    if out.empty:
        return out
    out = out.sort_values(["entry_date", "exit_date"]).reset_index(drop=True)
    out["branch_rank"] = branch_rank
    out["Condition"] = branch.condition
    out["kind"] = classify_branch(branch.condition)
    return out


def load_selected_branch_level(branches: list[tuple[str, int, int]]):
    frames = []
    curve_series: dict[str, pd.Series] = {}
    trades_by_component: dict[str, pd.DataFrame] = {}
    for branch_rank, (ticker, period, threshold) in enumerate(branches):
        branch = build_branch(ticker, period, threshold)
        df = opt.trim_to_start_date(opt.load_price_df(ticker))
        if df is None or df.empty:
            continue
        curve, trades_df = opt.replay_branch(branch, df, "rsi_or_qs")
        if curve is None or curve.empty or trades_df is None or trades_df.empty:
            continue
        component = branch.condition
        curve_series[component] = curve.rename(component)
        trades = trades_df.copy()
        trades["entry_date"] = pd.to_datetime(trades["entry_date"]).dt.normalize()
        trades["exit_date"] = pd.to_datetime(trades["exit_date"]).dt.normalize()
        trades["branch_rank"] = branch_rank
        trades["component"] = component
        trades["kind"] = classify_branch(component)
        trades_by_component[component] = trades
        for idx, row in trades.reset_index(drop=True).iterrows():
            frames.append(
                {
                    "trade_id": f"{component}__{idx}",
                    "condition": component,
                    "entry_date": row["entry_date"],
                    "exit_date": row["exit_date"],
                    "branch_rank": branch_rank,
                    "kind": classify_branch(component),
                    "pnl_pct": row["pnl_pct"],
                    "pnl_dollar": row["pnl_dollar"],
                }
            )
    raw = pd.DataFrame(frames)
    if raw.empty:
        return raw, raw, curve_series, trades_by_component
    selected = (
        raw.sort_values(["entry_date", "branch_rank", "exit_date", "condition"])
        .drop_duplicates(subset=["entry_date"], keep="first")
        .reset_index(drop=True)
    )
    raw = raw.sort_values(["entry_date", "branch_rank", "exit_date", "condition"]).reset_index(drop=True)
    return raw, selected, curve_series, trades_by_component


def build_portfolio(portfolio_name: str, selected_trades: pd.DataFrame, curve_series: dict[str, pd.Series], trades_by_component: dict[str, pd.DataFrame]):
    curve_df = pd.concat(curve_series.values(), axis=1, sort=True).sort_index(axis=1).ffill().fillna(0.0).sort_index()
    branch_daily_pnl_df = curve_df.diff().fillna(0.0)

    selected_ids = set(selected_trades["trade_id"].tolist())
    trade_id_df = pd.DataFrame("", index=curve_df.index, columns=curve_df.columns, dtype=object)
    trade_meta: dict[str, dict[str, object]] = {}

    for component, trades_df in trades_by_component.items():
        for idx, row in trades_df.reset_index(drop=True).iterrows():
            trade_id = f"{component}__{idx}"
            if trade_id not in selected_ids:
                continue
            # Causal fix: strict ">" so a trade bought at day D's close joins the
            # 1/N divisor only from D+1. With ">=", the new trade ($0 P&L on D)
            # retroactively diluted its own entry day's losses; entries cluster on
            # big down days, so the equity curve booked only N/(N+entries) of each
            # crash day. Same trades: >= gives ~40% CAGR / 35% max DD; > gives
            # ~16% CAGR / 85% max DD, matching a broker-style daily replay.
            mask = (trade_id_df.index > row["entry_date"]) & (trade_id_df.index <= row["exit_date"])
            trade_id_df.loc[mask, component] = trade_id
            meta = row.to_dict()
            meta["trade_id"] = trade_id
            trade_meta[trade_id] = meta

    equity_values = []
    invested_values = []
    prev_equity = 100_000.0
    trade_rows = []
    active_states: dict[str, dict[str, object]] = {}

    for dt in curve_df.index:
        ids_row = trade_id_df.loc[dt]
        active_components = [component for component in curve_df.columns if ids_row[component] != ""]
        active_count = len(active_components)
        weight = (1.0 / active_count) if active_count > 0 else 0.0
        portfolio_daily_dollar = float(branch_daily_pnl_df.loc[dt, active_components].sum() * weight) if active_components else 0.0

        for component in active_components:
            trade_id = ids_row[component]
            daily_pnl = float(branch_daily_pnl_df.at[dt, component]) * weight
            if trade_id not in active_states:
                meta = trade_meta[trade_id]
                active_states[trade_id] = {
                    "component": portfolio_name,
                    "condition": meta["condition"],
                    "entry_date": meta["entry_date"],
                    "exit_date": meta["exit_date"],
                    "hold_days_cal": meta["hold_days_cal"],
                    "kind": meta["kind"],
                    "pnl_dollar": 0.0,
                    "pnl_pct": meta["pnl_pct"],
                }
            active_states[trade_id]["pnl_dollar"] = float(active_states[trade_id]["pnl_dollar"]) + daily_pnl

        prev_equity += portfolio_daily_dollar
        equity_values.append(prev_equity)
        invested_values.append(100.0 if active_components else 0.0)

    for state in active_states.values():
        row = dict(state)
        row["pnl_dollar"] = round(float(row["pnl_dollar"]), 2)
        trade_rows.append(row)
    port_trades = pd.DataFrame(trade_rows)
    if not port_trades.empty:
        port_trades["entry_date"] = pd.to_datetime(port_trades["entry_date"])
        port_trades["exit_date"] = pd.to_datetime(port_trades["exit_date"])
        port_trades = port_trades.sort_values(["entry_date", "condition"]).reset_index(drop=True)

    port_eq = pd.Series(equity_values, index=curve_df.index, name=portfolio_name)
    invested_pct = pd.Series(invested_values, index=curve_df.index, name="InvestedPct")
    return port_eq, port_trades, invested_pct


def trade_count(df: pd.DataFrame, sample: str) -> int:
    dates = pd.to_datetime(df["entry_date"]).dt.normalize()
    if sample == "IS":
        return int((dates <= IS_END_DATE).sum())
    return int((dates >= OOS_START_DATE).sum())


def summarize_system(condition: str, port_eq: pd.Series, port_trades: pd.DataFrame, invested_pct: pd.Series, corr_counts: dict[str, int], noncorr_counts: dict[str, int]):
    spy_adj = opt.load_spy_benchmark()
    rows = []
    for sample, start, end in (
        ("IS", pd.Timestamp(port_eq.index[0]), min(IS_END_DATE, pd.Timestamp(port_eq.index[-1]))),
        ("OOS", max(OOS_START_DATE, pd.Timestamp(port_eq.index[0])), pd.Timestamp(port_eq.index[-1])),
    ):
        metrics = summarize_system_slice_full(sample, port_eq, invested_pct, port_trades, spy_adj, start, end)
        if metrics is None:
            continue
        rows.append({
            "Condition": condition,
            "Sample": sample,
            "Period Start": metrics["Period Start"],
            "Period End": metrics["Period End"],
            "Exit": "QS / RSI",
            "TIMAR1": metrics["TIMAR1"],
            "Max DD %": metrics["Max DD %"],
            "SPY Max DD": metrics["SPY Max DD"],
            "Time In Market %": metrics["Time In Market %"],
            "Time In Cash%": metrics["Time In Cash%"],
            "Total Correlated Trades": corr_counts.get(sample, ""),
            "Non Correlated Trades": noncorr_counts.get(sample, ""),
            "AVG Holding Period": metrics["AVG Holding Period"],
            "Max Holding Period": metrics["Max Holding Period"],
            "CAGR %": metrics["CAGR %"],
            "CAGR % Projection": metrics["CAGR % Projection"],
            "Return $": metrics["Return $"],
            "SPY Profit %": metrics["SPY Profit %"],
            "Trade EFF x CAGR 100%": metrics["Trade EFF x CAGR 100%"],
            "W% x AVG P&L%\n(Trade Eff)": metrics["W% x PL%\n(Trade Eff)"],
            "Win %": metrics["Win %"],
            "AVG P&L %": metrics["AVG P&L %"],
            "Return / Drawdown (CALMAR)": metrics["Return / Drawdown (CALMAR)"],
            "Reward to Risk Ratio": metrics["Reward to Risk Ratio"],
            "Average Profit Per Trade %": metrics["Average Profit Per Trade %"],
            "Avg Winning Trade %": metrics["Avg Winning Trade %"],
            "Profit %": metrics["Profit %"],
        })
    return rows


def inverse_label(kind: str) -> str:
    if kind == "inverse_nl":
        return "1 Buy NL"
    if kind == "inverse_l":
        return "1 Buy L"
    return ""


def inverse_count_label(group: pd.DataFrame) -> str:
    counts = group["kind"].value_counts().to_dict()
    parts = []
    if counts.get("inverse_l", 0):
        parts.append(f"{counts['inverse_l']} Buy{'s' if counts['inverse_l'] != 1 else ''} L")
    if counts.get("inverse_nl", 0):
        parts.append(f"{counts['inverse_nl']} Buy{'s' if counts['inverse_nl'] != 1 else ''} NL")
    return "\n".join(parts)


def build_trade_rows(raw_all: pd.DataFrame, selected_all: pd.DataFrame) -> list[list[str]]:
    rows: list[list[str]] = []
    total_kept = len(selected_all)
    rows.append(["", f"Long + Inverse Trade Log\n1 Trade Per Day | {total_kept} Unique Trades Total"] + [""] * 10 + ["Open Trade Log"] + [""] * 27)
    rows.append(["", "Date", "Condition", "Daily Trades", "Inverse Daily Trades", "Dup Trades", "Buy Date", "Sell Date", "Profit %", "Profit $"] + [""] * 4 + SUMMARY_COLUMNS)

    selected_ids = set(selected_all["trade_id"].tolist())
    groups = []
    for dt, grp in raw_all.groupby("entry_date", sort=False):
        grp = grp.reset_index(drop=True).copy()
        grp["is_kept"] = grp["trade_id"].isin(selected_ids)
        kept = grp[grp["is_kept"]].copy()
        ignored = grp[~grp["is_kept"]].copy()
        if kept.empty:
            continue
        ordered = pd.concat([kept, ignored], ignore_index=True)
        groups.append((pd.Timestamp(dt), ordered))
    groups.sort(key=lambda x: x[0], reverse=True)

    current_year = None
    current_month = None
    for dt, group in groups:
        if dt.year != current_year:
            year_df = selected_all[selected_all["entry_date"].dt.year == dt.year]
            rows.append(["", str(dt.year), "", f"{len(year_df)} Buys", inverse_count_label(year_df), "", "", "", "", ""] + [""] * (4 + len(SUMMARY_COLUMNS)))
            current_year = dt.year
            current_month = None

        month_label = month_name(dt)
        if month_label != current_month:
            month_df = selected_all[(selected_all["entry_date"].dt.year == dt.year) & (selected_all["entry_date"].dt.month == dt.month)]
            rows.append(["", month_label, "", f"{len(month_df)} Buys", inverse_count_label(month_df), "", "", "", "", ""] + [""] * (4 + len(SUMMARY_COLUMNS)))
            current_month = month_label

        kept = group.iloc[0]
        dup_count = len(group) - 1
        rows.append([
            "",
            fmt_trade_date(dt),
            kept["condition"],
            "",
            inverse_label(kept["kind"]),
            str(dup_count),
            fmt_trade_date(dt),
            fmt_trade_date(pd.Timestamp(kept["exit_date"])),
            fmt_pct(float(kept["pnl_pct"])),
            fmt_money(float(kept["pnl_dollar"])),
        ] + [""] * (4 + len(SUMMARY_COLUMNS)))

        for _, ignored in group.iloc[1:].iterrows():
            rows.append([
                "",
                fmt_trade_date(dt),
                ignored["condition"],
                "",
                "",
                "",
                fmt_trade_date(dt),
                fmt_trade_date(pd.Timestamp(ignored["exit_date"])),
                fmt_pct(float(ignored["pnl_pct"])),
                fmt_money(float(ignored["pnl_dollar"])),
            ] + [""] * (4 + len(SUMMARY_COLUMNS)))
    return rows


def main() -> int:
    long_raw, long_selected, long_curves, long_trades_by_comp = load_selected_branch_level(LONG_BRANCHES)
    inv_raw, inv_selected, inv_curves, inv_trades_by_comp = load_selected_branch_level(INVERSE_NL_BRANCHES + INVERSE_L_BRANCHES)
    all_raw, all_selected, all_curves, all_trades_by_comp = load_selected_branch_level(ALL_BRANCHES)

    long_eq, long_trades, long_inv = build_portfolio("Long Leveraged Combo", long_selected, long_curves, long_trades_by_comp)
    inv_eq, inv_trades, inv_inv = build_portfolio("Inverse Combo", inv_selected, inv_curves, inv_trades_by_comp)
    all_eq, all_trades, all_inv = build_portfolio("Long + Inverse Combined", all_selected, all_curves, all_trades_by_comp)

    survivor_long = {
        "IS": trade_count(all_selected[all_selected["kind"] == "long"], "IS"),
        "OOS": trade_count(all_selected[all_selected["kind"] == "long"], "OOS"),
    }
    survivor_inv = {
        "IS": trade_count(all_selected[all_selected["kind"] != "long"], "IS"),
        "OOS": trade_count(all_selected[all_selected["kind"] != "long"], "OOS"),
    }

    summary_rows = []
    summary_rows.extend(summarize_system("Long Leveraged Combo", long_eq, long_trades, long_inv, {"IS": trade_count(long_selected, "IS"), "OOS": trade_count(long_selected, "OOS")}, survivor_long))
    summary_rows.extend(summarize_system("Inverse Combo", inv_eq, inv_trades, inv_inv, {"IS": trade_count(inv_selected, "IS"), "OOS": trade_count(inv_selected, "OOS")}, survivor_inv))
    summary_rows.extend(summarize_system("Long + Inverse Combined", all_eq, all_trades, all_inv, {"IS": trade_count(long_selected, "IS") + trade_count(inv_selected, "IS"), "OOS": trade_count(long_selected, "OOS") + trade_count(inv_selected, "OOS")}, {"IS": trade_count(all_selected, "IS"), "OOS": trade_count(all_selected, "OOS")}))

    rows = build_trade_rows(all_raw, all_selected)

    # Put summary block on the right near the top, keeping CSV sheet-style layout.
    summary_start_row = 2
    summary_start_col = 14
    for i, item in enumerate(summary_rows):
        target_row = summary_start_row + i
        while len(rows) <= target_row:
            rows.append([""] * len(rows[0]))
        if len(rows[target_row]) < summary_start_col + len(SUMMARY_COLUMNS):
            rows[target_row].extend([""] * (summary_start_col + len(SUMMARY_COLUMNS) - len(rows[target_row])))
        for j, col in enumerate(SUMMARY_COLUMNS):
            rows[target_row][summary_start_col + j] = item.get(col, "")

    # Add a few right-side labels similar to the current sheet.
    if len(rows) > 2:
        rows[2][summary_start_col] = "Long Leveraged Combo"
    if len(rows) > 4:
        rows[4][summary_start_col] = "Inverse Combo"
    if len(rows) > 6:
        rows[6][summary_start_col] = "Long + Inverse Combined"

    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerows(rows)

    print(f"Long correlated OOS trades: {trade_count(long_selected, 'OOS')}", flush=True)
    print(f"Inverse correlated OOS trades: {trade_count(inv_selected, 'OOS')}", flush=True)
    print(f"Combined unique OOS trades: {trade_count(all_selected, 'OOS')}", flush=True)
    print(f"Wrote {OUTPUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
