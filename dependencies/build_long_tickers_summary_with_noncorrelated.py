from __future__ import annotations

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


IS_END_DATE = pd.Timestamp("2019-12-31")
OOS_START_DATE = pd.Timestamp("2020-01-01")
OUTPUT = ROOT / "long_tickers_summary_with_noncorrelated.csv"

SYSTEMS: list[tuple[str, list[tuple[str, int, int]]]] = [
    ("TQQQ 4 Branch Combo First Trigger", [("TQQQ", 10, 28), ("TQQQ", 10, 29), ("TQQQ", 12, 32), ("TQQQ", 13, 33)]),
    ("UPRO 5 Branch Combo First Trigger", [("UPRO", 10, 26), ("UPRO", 19, 37), ("UPRO", 21, 38), ("UPRO", 20, 38), ("UPRO", 9, 27)]),
    ("UDOW 5 Branch Combo First Trigger", [("UDOW", 10, 24), ("UDOW", 21, 38), ("UDOW", 19, 37), ("UDOW", 21, 39), ("UDOW", 9, 27)]),
    ("TECL 7 Branch Combo First Trigger", [("TECL", 10, 29), ("TECL", 14, 33), ("TECL", 17, 35), ("TECL", 13, 32), ("TECL", 12, 31), ("TECL", 20, 37), ("TECL", 18, 36)]),
    ("SSO 3 Branch Combo First Trigger", [("SSO", 8, 24), ("SSO", 7, 22), ("SSO", 6, 19)]),
    ("SOXL 5 Branch Combo First Trigger", [("SOXL", 8, 27), ("SOXL", 10, 29), ("SOXL", 7, 24), ("SOXL", 15, 35), ("SOXL", 9, 29)]),
    ("QLD 6 Branch Combo First Trigger", [("QLD", 7, 23), ("QLD", 10, 28), ("QLD", 8, 25), ("QLD", 6, 20), ("QLD", 9, 27), ("QLD", 9, 28)]),
    ("TMF 7 Branch Combo First Trigger", [("TMF", 12, 31), ("TMF", 15, 34), ("TMF", 21, 36), ("TMF", 16, 33), ("TMF", 15, 33), ("TMF", 16, 34), ("TMF", 11, 30)]),
    ("TNA 5 Branch Combo First Trigger", [("TNA", 6, 21), ("TNA", 20, 36), ("TNA", 15, 35), ("TNA", 17, 36), ("TNA", 18, 37)]),
    ("UCO 6 Branch Combo First Trigger", [("UCO", 21, 47), ("UCO", 19, 46), ("UCO", 20, 47), ("UCO", 7, 53), ("UCO", 8, 53), ("UCO", 7, 52)]),
    ("AGQ 5 Branch Combo First Trigger", [("AGQ", 20, 35), ("AGQ", 21, 34), ("AGQ", 17, 33), ("AGQ", 20, 34), ("AGQ", 19, 34)]),
]

FINAL_COMBO_NAME = "Long Tickers Combined First Trigger"

OUTPUT_COLUMNS = [
    "Section",
    "Condition",
    "Sample",
    "Period Start",
    "Period End",
    "Exit",
    "TIMAR1",
    "Max DD %",
    "SPY Max DD",
    "Time In Market %",
    "Time In Cash%",
    "Total Correlated Trades",
    "Non Correlated Trades",
    "AVG Holding Period",
    "Max Holding Period",
    "CAGR %",
    "CAGR % Projection",
    "Return $",
    "SPY Profit %",
    "Trade EFF x CAGR 100%",
    "W% x AVG P&L%\n(Trade Eff)",
    "Win %",
    "AVG P&L %",
    "Return / Drawdown (CALMAR)",
    "Reward to Risk Ratio",
    "Average Profit Per Trade %",
    "Avg Winning Trade %",
    "Profit %",
]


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


def sample_mask(trades: pd.DataFrame, sample: str) -> pd.Series:
    entry = pd.to_datetime(trades["entry_date"]).dt.normalize()
    if sample == "IS":
        return entry <= IS_END_DATE
    return entry >= OOS_START_DATE


def load_system_components(
    system_name: str,
    branches: list[tuple[str, int, int]],
    system_rank: int,
) -> tuple[pd.DataFrame, dict[str, pd.Series], dict[str, pd.DataFrame]]:
    selected_trade_rows: list[dict[str, object]] = []
    curve_series: dict[str, pd.Series] = {}
    trades_by_component: dict[str, pd.DataFrame] = {}

    for branch_rank, (ticker, period, threshold) in enumerate(branches):
        branch = build_branch(ticker, period, threshold)
        df = opt.trim_to_start_date(opt.load_price_df(ticker))
        if df is None or df.empty:
            continue
        curve, trades_df = opt.replay_branch(branch, df, branch.best_exit)
        if curve is None or curve.empty or trades_df is None or trades_df.empty:
            continue

        component = branch.condition
        curve_series[component] = curve.rename(component)
        trades = trades_df.copy()
        trades["entry_date"] = pd.to_datetime(trades["entry_date"]).dt.normalize()
        trades["exit_date"] = pd.to_datetime(trades["exit_date"]).dt.normalize()
        trades["component"] = component
        trades["system_name"] = system_name
        trades["system_rank"] = system_rank
        trades["branch_rank"] = branch_rank
        trades_by_component[component] = trades

        for idx, row in trades.reset_index(drop=True).iterrows():
            selected_trade_rows.append(
                {
                    "trade_id": f"{system_name}__{component}__{idx}",
                    "component": component,
                    "system_name": system_name,
                    "system_rank": system_rank,
                    "branch_rank": branch_rank,
                    "ticker": row["ticker"],
                    "condition": row["condition"],
                    "entry_date": row["entry_date"],
                    "exit_date": row["exit_date"],
                }
            )

    if not selected_trade_rows:
        raise RuntimeError(f"No trades for system: {system_name}")

    selected_trades = (
        pd.DataFrame(selected_trade_rows)
        .sort_values(["entry_date", "branch_rank", "exit_date", "condition"])
        .drop_duplicates(subset=["entry_date"], keep="first")
        .reset_index(drop=True)
    )
    return selected_trades, curve_series, trades_by_component


def build_portfolio(
    portfolio_name: str,
    selected_trades: pd.DataFrame,
    curve_series: dict[str, pd.Series],
    trades_by_component: dict[str, pd.DataFrame],
) -> tuple[pd.Series, pd.DataFrame, pd.Series]:
    curve_df = pd.concat(curve_series.values(), axis=1, sort=True).sort_index(axis=1).ffill().fillna(0.0).sort_index()
    branch_daily_pnl_df = curve_df.diff().fillna(0.0)

    selected_ids = set(selected_trades["trade_id"].tolist())
    trade_id_df = pd.DataFrame("", index=curve_df.index, columns=curve_df.columns, dtype=object)
    trade_meta: dict[str, dict[str, object]] = {}

    for component, trades_df in trades_by_component.items():
        if trades_df.empty:
            continue
        for idx, row in trades_df.reset_index(drop=True).iterrows():
            trade_id = f"{row['system_name']}__{component}__{idx}"
            if trade_id not in selected_ids:
                continue
            # Causal fix (same as build_leverage_etfs_combos_same_layout_new_branches):
            # strict ">" so a trade entered at day D's close joins the 1/N divisor
            # only from D+1 instead of diluting its own entry day's losses.
            mask = (trade_id_df.index > row["entry_date"]) & (trade_id_df.index <= row["exit_date"])
            trade_id_df.loc[mask, component] = trade_id
            meta = row.to_dict()
            meta["trade_id"] = trade_id
            trade_meta[trade_id] = meta

    equity_values = []
    invested_values = []
    prev_equity = 100_000.0
    trade_states: dict[str, dict[str, object]] = {}

    for dt in curve_df.index:
        ids_row = trade_id_df.loc[dt]
        active_components = [component for component in curve_df.columns if ids_row[component] != ""]
        active_count = len(active_components)
        weight = (1.0 / active_count) if active_count > 0 else 0.0
        portfolio_daily_dollar = float(branch_daily_pnl_df.loc[dt, active_components].sum() * weight) if active_components else 0.0

        for component in active_components:
            trade_id = ids_row[component]
            daily_pnl = float(branch_daily_pnl_df.at[dt, component]) * weight
            if trade_id not in trade_states:
                meta = trade_meta[trade_id]
                trade_states[trade_id] = {
                    "component": portfolio_name,
                    "ticker": meta["ticker"],
                    "condition": meta["condition"],
                    "entry_date": meta["entry_date"],
                    "entry_price": meta["entry_price"],
                    "exit_date": meta["exit_date"],
                    "exit_price": meta["exit_price"],
                    "hold_days_cal": meta["hold_days_cal"],
                    "exit_reason": meta["exit_reason"],
                    "shares": meta["shares"],
                    "entry_alloc_dollar": 100_000.0 * weight,
                    "pnl_dollar": 0.0,
                    "pnl_pct": meta["pnl_pct"],
                }
            trade_states[trade_id]["pnl_dollar"] = float(trade_states[trade_id]["pnl_dollar"]) + daily_pnl

        prev_equity += portfolio_daily_dollar
        equity_values.append(prev_equity)
        invested_values.append(100.0 if active_components else 0.0)

    port_eq = pd.Series(equity_values, index=curve_df.index, name=portfolio_name)
    invested_pct = pd.Series(invested_values, index=curve_df.index, name="InvestedPct")

    trade_rows = []
    for state in trade_states.values():
        row = dict(state)
        row["pnl_dollar"] = round(float(row["pnl_dollar"]), 2)
        trade_rows.append(row)
    port_trades = pd.DataFrame(trade_rows)
    if not port_trades.empty:
        port_trades["entry_date"] = pd.to_datetime(port_trades["entry_date"])
        port_trades["exit_date"] = pd.to_datetime(port_trades["exit_date"])
        port_trades = port_trades.sort_values(["exit_date", "condition", "entry_date"]).reset_index(drop=True)

    return port_eq, port_trades, invested_pct


def build_summary_rows(
    section: str,
    condition_name: str,
    port_eq: pd.Series,
    port_trades: pd.DataFrame,
    invested_pct: pd.Series,
    correlated_counts: dict[str, int],
    non_correlated_counts: dict[str, int],
) -> list[dict[str, object]]:
    spy_adj = opt.load_spy_benchmark()
    rows: list[dict[str, object]] = []
    for sample, start, end in (
        ("IS", pd.Timestamp(port_eq.index[0]), min(IS_END_DATE, pd.Timestamp(port_eq.index[-1]))),
        ("OOS", max(OOS_START_DATE, pd.Timestamp(port_eq.index[0])), pd.Timestamp(port_eq.index[-1])),
    ):
        metrics = summarize_system_slice_full(sample, port_eq, invested_pct, port_trades, spy_adj, start, end)
        if metrics is None:
            continue
        rows.append(
            {
                "Section": section,
                "Condition": condition_name,
                "Sample": sample,
                "Period Start": metrics["Period Start"],
                "Period End": metrics["Period End"],
                "Exit": "QS / RSI",
                "TIMAR1": metrics["TIMAR1"],
                "Max DD %": metrics["Max DD %"],
                "SPY Max DD": metrics["SPY Max DD"],
                "Time In Market %": metrics["Time In Market %"],
                "Time In Cash%": metrics["Time In Cash%"],
                "Total Correlated Trades": correlated_counts.get(sample, ""),
                "Non Correlated Trades": non_correlated_counts.get(sample, ""),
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
            }
        )
    return rows


def main() -> int:
    system_details: list[dict[str, object]] = []
    all_system_selected: list[pd.DataFrame] = []
    total_corr_counts = {"IS": 0, "OOS": 0}

    for system_rank, (system_name, branches) in enumerate(SYSTEMS):
        selected_trades, curve_series, trades_by_component = load_system_components(system_name, branches, system_rank)
        port_eq, port_trades, invested_pct = build_portfolio(system_name, selected_trades, curve_series, trades_by_component)
        corr_counts = {
            "IS": int(sample_mask(selected_trades, "IS").sum()),
            "OOS": int(sample_mask(selected_trades, "OOS").sum()),
        }
        total_corr_counts["IS"] += corr_counts["IS"]
        total_corr_counts["OOS"] += corr_counts["OOS"]
        system_details.append(
            {
                "system_name": system_name,
                "selected_trades": selected_trades,
                "port_eq": port_eq,
                "port_trades": port_trades,
                "invested_pct": invested_pct,
                "corr_counts": corr_counts,
            }
        )
        all_system_selected.append(selected_trades)
        print(f"{system_name}: IS {corr_counts['IS']} | OOS {corr_counts['OOS']}", flush=True)

    final_selected = (
        pd.concat(all_system_selected, ignore_index=True)
        .sort_values(["entry_date", "system_rank", "branch_rank", "exit_date", "condition"])
        .drop_duplicates(subset=["entry_date"], keep="first")
        .reset_index(drop=True)
    )

    all_curve_series: dict[str, pd.Series] = {}
    all_trades_by_component: dict[str, pd.DataFrame] = {}
    for item in system_details:
        system_name = str(item["system_name"])
        selected_trades, curve_series, trades_by_component = load_system_components(
            system_name,
            next(branches for name, branches in SYSTEMS if name == system_name),
            next(i for i, (name, _) in enumerate(SYSTEMS) if name == system_name),
        )
        for k, v in curve_series.items():
            all_curve_series[f"{system_name} | {k}"] = v.rename(f"{system_name} | {k}")
        for k, v in trades_by_component.items():
            vv = v.copy()
            vv["component"] = f"{system_name} | {k}"
            all_trades_by_component[f"{system_name} | {k}"] = vv

    renamed_final_selected = final_selected.copy()
    renamed_final_selected["component"] = renamed_final_selected.apply(
        lambda r: f"{r['system_name']} | {r['component']}", axis=1
    )
    renamed_final_selected["trade_id"] = renamed_final_selected.apply(
        lambda r: f"{r['system_name']}__{r['component']}__"
        f"{int(str(r['trade_id']).rsplit('__', 1)[1])}",
        axis=1,
    )

    final_eq, final_trades, final_invested = build_portfolio(
        FINAL_COMBO_NAME,
        renamed_final_selected,
        all_curve_series,
        all_trades_by_component,
    )

    final_non_corr_counts = {
        "IS": int(sample_mask(final_selected, "IS").sum()),
        "OOS": int(sample_mask(final_selected, "OOS").sum()),
    }

    survivor_counts: dict[str, dict[str, int]] = {}
    for item in system_details:
        system_name = str(item["system_name"])
        mask = final_selected["system_name"] == system_name
        subset = final_selected.loc[mask]
        survivor_counts[system_name] = {
            "IS": int(sample_mask(subset, "IS").sum()) if not subset.empty else 0,
            "OOS": int(sample_mask(subset, "OOS").sum()) if not subset.empty else 0,
        }

    rows: list[dict[str, object]] = []
    rows.extend(
        build_summary_rows(
            "Combined Non-Correlated",
            FINAL_COMBO_NAME,
            final_eq,
            final_trades,
            final_invested,
            total_corr_counts,
            final_non_corr_counts,
        )
    )

    for item in system_details:
        rows.extend(
            build_summary_rows(
                "Individual Correlated Systems",
                str(item["system_name"]),
                item["port_eq"],  # type: ignore[arg-type]
                item["port_trades"],  # type: ignore[arg-type]
                item["invested_pct"],  # type: ignore[arg-type]
                item["corr_counts"],  # type: ignore[arg-type]
                survivor_counts[str(item["system_name"])],
            )
        )

    pd.DataFrame(rows, columns=OUTPUT_COLUMNS).to_csv(OUTPUT, index=False, encoding="utf-8-sig")
    print(f"Final combo non-correlated trades: IS {final_non_corr_counts['IS']} | OOS {final_non_corr_counts['OOS']}", flush=True)
    print(f"Wrote {OUTPUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
