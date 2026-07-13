from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

os.environ.setdefault("RUN_MIN_TIME_IN_MARKET", "2.0")
os.environ.setdefault("RUN_MIN_TRADES", "30")
os.environ.setdefault("RUN_SINGLE_TICKER_MIN_TRADES", "30")

ROOT = Path(__file__).resolve().parent
MB_SCRIPTS = ROOT.parent / "Automation Code" / "MB Systems" / "matrix_bt" / "scripts"
if str(MB_SCRIPTS) not in sys.path:
    sys.path.append(str(MB_SCRIPTS))

import run_backtester as rb  # type: ignore  # noqa: E402
from run_selected_branch_portfolio import (  # type: ignore  # noqa: E402
    SelectedBranch,
    best_exit_to_style,
    best_ma_to_int,
    best_ma_to_kind,
    load_price_df,
    parse_best_ma_specs,
    replay_branch,
    simulate_portfolio_with_cap,
)
from run_single_ticker_lt_best import (  # type: ignore  # noqa: E402
    MA_VARIANTS,
    SCENARIOS,
    build_ticker_cache,
    replay_detailed,
    summarize_ma_batch,
)


TICKERS = ["DIA", "XLK", "SPY", "QQQ"]
OUTPUT = ROOT / "best1_single_level_lt_dia_xlk_spy_qqq.csv"
IS_END_DATE = pd.Timestamp("2022-12-31")
OOS_START_DATE = pd.Timestamp("2023-01-01")

OUTPUT_COLUMNS = [
    "Ticker",
    "Condition",
    "Mode",
    "Period",
    "Threshold",
    "Best Exit",
    "Best MA",
    "ETF Sector",
    "Period Start",
    "Period End",
    "TIMAR1",
    "Max Drawdown %",
    "Time In Market %",
    "AVG TIMAR % / Year",
    "IS TIMAR (IS all Time)",
    "Median TIMAR per Year",
    "Total Trades",
    "AVG Trades Per Month",
    "Avg Trades Per Day",
    "CAGR %",
    "Win %",
    "AVG P&L %",
    "Return / Drawdown (CALMAR)",
    "Reward to Risk Ratio",
    "Average Profit Per Trade %",
    "Avg Winning Trade %",
]

SYSTEM_OUTPUT_COLUMNS = [
    "Sample",
    "Period Start",
    "Period End",
    "Profit %",
    "TIMAR1",
    "Max Drawdown %",
    "SPY Max DD",
    "Time In Market %",
    "Time In Cash%",
    "TIMAR%",
    "Total Trades",
    "AVG Trades Per Month",
    "Avg Trades Per Day",
    "CAGR %",
    "CAGR % Projection",
    "Return $",
    "SPY Profit %",
    "Win %",
    "AVG P&L %",
    "Return / Drawdown (CALMAR)",
    "Reward to Risk Ratio",
    "Average Profit Per Trade %",
    "Avg Winning Trade %",
]

COMBINED_OUTPUT_COLUMNS = [
    "Section",
    "Sample",
    "Ticker",
    "Condition",
    "Mode",
    "Period",
    "Threshold",
    "Best Exit",
    "Best MA",
    "ETF Sector",
    "Period Start",
    "Period End",
    "Profit %",
    "TIMAR1",
    "Max Drawdown %",
    "SPY Max DD",
    "Time In Market %",
    "Time In Cash%",
    "TIMAR%",
    "AVG TIMAR % / Year",
    "IS TIMAR (IS all Time)",
    "Median TIMAR per Year",
    "Total Trades",
    "AVG Trades Per Month",
    "Avg Trades Per Day",
    "CAGR %",
    "CAGR % Projection",
    "Return $",
    "SPY Profit %",
    "Win %",
    "AVG P&L %",
    "Return / Drawdown (CALMAR)",
    "Reward to Risk Ratio",
    "Average Profit Per Trade %",
    "Avg Winning Trade %",
]


def compute_common_start_date() -> pd.Timestamp:
    starts: list[pd.Timestamp] = []
    for ticker in TICKERS:
        df = load_price_df(ticker)
        if df is None or df.empty:
            continue
        starts.append(pd.Timestamp(df["Date"].min()))
    if not starts:
        raise RuntimeError("Could not determine a common start date for DIA / XLK / SPY / QQQ.")
    return max(starts)


def trim_to_start_date(df: pd.DataFrame | None, start_date: pd.Timestamp | None = None) -> pd.DataFrame | None:
    if df is None or df.empty:
        return df
    effective_start = start_date if start_date is not None else compute_common_start_date()
    out = df.copy()
    out["Date"] = pd.to_datetime(out["Date"])
    out = out[out["Date"] >= effective_start].sort_values("Date").reset_index(drop=True)
    return out if not out.empty else None


def choose_best_lt_branch_for_ticker(ticker: str) -> dict | None:
    full_df = load_price_df(ticker)
    full_df = trim_to_start_date(full_df)
    df = None if full_df is None else full_df[full_df["Date"] <= IS_END_DATE].copy().reset_index(drop=True)
    df = trim_to_start_date(df)
    if df is None:
        return None

    settings = rb.load_settings()
    min_trades = int(os.environ.get("RUN_SINGLE_TICKER_MIN_TRADES", os.environ.get("RUN_MIN_TRADES", rb.MIN_TRADES)))
    cache = build_ticker_cache(df)
    rows: list[dict] = []

    for period in range(rb.PERIOD_MIN, rb.PERIOD_MAX + 1):
        for entry_ma, best_ma in MA_VARIANTS:
            rows.extend(summarize_ma_batch(ticker, cache, period, "lt", entry_ma, best_ma, min_trades))

    if not rows:
        return None

    summary_df = (
        pd.DataFrame(rows)
        .sort_values(["condition", "_timar_num", "_cagr_num"], ascending=[True, False, False], kind="stable")
        .drop_duplicates(subset=["condition"], keep="first")
    )
    if summary_df.empty:
        return None

    best = (
        summary_df.sort_values(["_timar_num", "_cagr_num", "condition"], ascending=[False, False, True], kind="stable")
        .iloc[0]
        .to_dict()
    )
    scenario = next(s for s in SCENARIOS if s.best_exit == best["best_exit"] and s.best_ma == best["best_ma"])
    metrics = replay_detailed(ticker, cache, int(best["period"]), int(best["threshold"]), "lt", scenario)
    return {
        "Ticker": ticker,
        "Condition": best["condition"],
        "Mode": "LT",
        "Period": int(best["period"]),
        "Threshold": int(best["threshold"]),
        "Best Exit": best["best_exit"],
        "Best MA": best["best_ma"],
        **{col: metrics.get(col, "") for col in OUTPUT_COLUMNS if col not in {"Ticker", "Condition", "Mode", "Period", "Threshold", "Best Exit", "Best MA"}},
    }


def build_selected_branch(row: dict) -> SelectedBranch:
    best_ma_label = str(row.get("Best MA", "") or "").strip()
    return SelectedBranch(
        ticker=str(row["Ticker"]).strip(),
        condition=str(row["Condition"]).strip(),
        mode="lt",
        period=int(row["Period"]),
        threshold=int(row["Threshold"]),
        best_exit=best_exit_to_style(row.get("Best Exit", "")),
        best_ma=best_ma_to_int(best_ma_label),
        best_ma_kind=best_ma_to_kind(best_ma_label),
        best_ma_specs=parse_best_ma_specs(best_ma_label),
        best_ma_label=best_ma_label,
    )


def load_spy_benchmark() -> pd.Series:
    spy_df = load_price_df("SPY")
    spy_df = trim_to_start_date(spy_df)
    if spy_df is None or spy_df.empty:
        raise RuntimeError("Missing SPY price data for benchmark calculations.")
    return spy_df.set_index("Date")["Adj_Close"].astype(float).sort_index()


def format_money(value: float) -> str:
    return f"${value:,.0f}" if value >= 0 else f"-${abs(value):,.0f}"


def compute_spy_slice_metrics(spy_adj: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> tuple[str, str]:
    spy_slice = spy_adj[(spy_adj.index >= start) & (spy_adj.index <= end)].dropna()
    if spy_slice.empty:
        return "", ""
    start_price = float(spy_slice.iloc[0])
    end_price = float(spy_slice.iloc[-1])
    spy_profit = ((end_price - start_price) / start_price) * 100.0 if start_price > 0.0 else 0.0
    spy_curve = spy_slice / start_price
    spy_dd = spy_curve / spy_curve.cummax() - 1.0
    spy_max_dd = abs(float(spy_dd.min())) * 100.0 if len(spy_dd) else 0.0
    return rb.fmt_pct(spy_profit, 1), rb.fmt_pct(spy_max_dd, 1)


def summarize_system_slice(
    sample: str,
    port_eq: pd.Series,
    invested_pct: pd.Series,
    port_trades: pd.DataFrame,
    spy_adj: pd.Series,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> dict | None:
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
    months = max(((eq_part.index[-1] - eq_part.index[0]).days / 30.4375), 1.0)
    avg_trades_per_month = total_trades / months
    avg_trades_per_day = total_trades / max(len(eq_part), 1)

    if period_trades.empty:
        win_pct = avg_pnl_pct = avg_profit_per_trade_pct = avg_winning_trade_pct = reward_to_risk = 0.0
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

    spy_profit, spy_max_dd = compute_spy_slice_metrics(spy_adj, eq_part.index[0], eq_part.index[-1])
    return {
        "Sample": sample,
        "Period Start": str(eq_part.index[0].date()),
        "Period End": str(eq_part.index[-1].date()),
        "Profit %": rb.fmt_pct(profit_pct, 1),
        "TIMAR1": rb.fmt_ratio(timar1, 2),
        "Max Drawdown %": rb.fmt_pct(max_dd_pct, 1),
        "SPY Max DD": spy_max_dd,
        "Time In Market %": rb.fmt_pct(tim_pct, 1),
        "Time In Cash%": rb.fmt_pct(time_in_cash_pct, 1),
        "TIMAR%": rb.fmt_pct(timar, 1),
        "Total Trades": total_trades,
        "AVG Trades Per Month": round(avg_trades_per_month, 2),
        "Avg Trades Per Day": round(avg_trades_per_day, 3),
        "CAGR %": rb.fmt_pct(cagr, 1),
        "CAGR % Projection": rb.fmt_pct(cagr_projection, 1),
        "Return $": format_money(end_val - start_val),
        "SPY Profit %": spy_profit,
        "Win %": rb.fmt_pct(win_pct, 1),
        "AVG P&L %": rb.fmt_pct(avg_pnl_pct, 2),
        "Return / Drawdown (CALMAR)": rb.fmt_ratio(rtdd, 2),
        "Reward to Risk Ratio": rb.fmt_ratio(reward_to_risk, 2),
        "Average Profit Per Trade %": rb.fmt_pct(avg_profit_per_trade_pct, 2),
        "Avg Winning Trade %": rb.fmt_pct(avg_winning_trade_pct, 2),
    }


def build_system_results(selected_branches: list[SelectedBranch]) -> pd.DataFrame:
    curves: list[pd.Series] = []
    trades_by_component: dict[str, pd.DataFrame] = {}
    for branch in selected_branches:
        df = load_price_df(branch.ticker)
        df = trim_to_start_date(df)
        if df is None or df.empty:
            continue
        curve, trades_df = replay_branch(branch, df, branch.best_exit)
        if curve is None or curve.empty:
            continue
        curves.append(curve)
        trades_by_component[str(curve.name)] = trades_df if trades_df is not None else pd.DataFrame()

    if not curves:
        raise RuntimeError("No branch equity curves were produced for the selected system.")

    curve_df = pd.concat(curves, axis=1, sort=True).sort_index(axis=1).ffill().fillna(0.0).sort_index()
    port_eq, port_trades, invested_pct, _active_counts = simulate_portfolio_with_cap(curve_df, trades_by_component, 0.25)
    spy_adj = load_spy_benchmark()

    rows: list[dict] = []
    is_start = pd.Timestamp(port_eq.index[0])
    is_end = min(IS_END_DATE, pd.Timestamp(port_eq.index[-1]))
    oos_start = max(OOS_START_DATE, pd.Timestamp(port_eq.index[0]))
    oos_end = pd.Timestamp(port_eq.index[-1])

    is_row = summarize_system_slice("IS", port_eq, invested_pct, port_trades, spy_adj, is_start, is_end)
    if is_row is not None:
        rows.append(is_row)
    oos_row = summarize_system_slice("OOS", port_eq, invested_pct, port_trades, spy_adj, oos_start, oos_end)
    if oos_row is not None:
        rows.append(oos_row)

    return pd.DataFrame(rows, columns=SYSTEM_OUTPUT_COLUMNS)


def build_combined_output(branch_rows: list[dict], system_df: pd.DataFrame) -> pd.DataFrame:
    combined_rows: list[dict] = []

    for row in branch_rows:
        out = {col: "" for col in COMBINED_OUTPUT_COLUMNS}
        out["Section"] = "Selected Branches"
        for key, value in row.items():
            if key in out:
                out[key] = value
        combined_rows.append(out)

    if combined_rows and not system_df.empty:
        combined_rows.append({col: "" for col in COMBINED_OUTPUT_COLUMNS})

    for row in system_df.to_dict(orient="records"):
        out = {col: "" for col in COMBINED_OUTPUT_COLUMNS}
        out["Section"] = "System IS/OOS"
        for key, value in row.items():
            if key in out:
                out[key] = value
        combined_rows.append(out)

    return pd.DataFrame(combined_rows, columns=COMBINED_OUTPUT_COLUMNS)


def main() -> int:
    out_rows: list[dict] = []
    selected_branches: list[SelectedBranch] = []
    for ticker in TICKERS:
        best = choose_best_lt_branch_for_ticker(ticker)
        if best is None:
            out_rows.append(
                {
                    "Ticker": ticker,
                    "Condition": "None survived the filters",
                    "Mode": "LT",
                    "Period": "",
                    "Threshold": "",
                    "Best Exit": "",
                    "Best MA": "",
                }
            )
            print(f"{ticker}: no LT branch survived the filters")
            continue
        out_rows.append(best)
        selected_branches.append(build_selected_branch(best))
        print(
            f"{ticker}: {best['Condition']} | Exit {best['Best Exit']} | "
            f"MA {best['Best MA']} | TIMAR1 {best['TIMAR1']} | CAGR {best['CAGR %']}"
        )

    system_df = build_system_results(selected_branches) if selected_branches else pd.DataFrame(columns=SYSTEM_OUTPUT_COLUMNS)
    build_combined_output(out_rows, system_df).to_csv(OUTPUT, index=False, encoding="utf-8-sig")
    if selected_branches:
        print("Included system IS/OOS rows in the same CSV.")
    print(f"Wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
