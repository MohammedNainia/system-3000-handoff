from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import build_long_tickers_summary_with_noncorrelated as longmod


OUTPUT = ROOT / "long_543_trades_yearly_by_maxdd_class.csv"
START_YEAR = 2010
END_YEAR = 2026

MAX20_IS_DD_CONDITIONS = {
    "8d RSI SSO LT24",
    "7d RSI SSO LT22",
    "6d RSI SSO LT19",
    "8d RSI SOXL LT27",
    "10d RSI SOXL LT29",
    "7d RSI SOXL LT24",
    "15d RSI SOXL LT35",
    "9d RSI SOXL LT29",
    "7d RSI QLD LT23",
    "10d RSI QLD LT28",
    "8d RSI QLD LT25",
    "6d RSI QLD LT20",
    "9d RSI QLD LT27",
    "9d RSI QLD LT28",
    "12d RSI TMF LT31",
    "15d RSI TMF LT34",
    "21d RSI TMF LT36",
    "16d RSI TMF LT33",
    "15d RSI TMF LT33",
    "16d RSI TMF LT34",
    "11d RSI TMF LT30",
}

OUTPUT_COLUMNS = [
    "Year",
    "Condition",
    "Period Start",
    "Period End",
    "ETFs Traded",
    "Exit",
    "TIMAR1",
    "Max DD %",
    "SPY Max DD",
    "Time In Market %",
    "Time In Cash%",
    "Total Trades",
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


def clean(value: object) -> object:
    if isinstance(value, float) and (pd.isna(value) or value in (float("inf"), float("-inf"))):
        return ""
    if isinstance(value, str) and value.strip().lower() in {"inf", "-inf", "infinity", "-infinity"}:
        return ""
    return value


def pct_number(value: object) -> float:
    text = str(value).strip().replace("%", "").replace(",", "")
    if not text:
        return 0.0
    return float(text)


def fmt_pct(value: float) -> str:
    return f"{value:.2f}%"


def etfs_traded(selected: pd.DataFrame) -> int | str:
    if selected.empty:
        return ""
    return int(selected["ticker"].dropna().astype(str).nunique())


def use_profit_as_cagr(metrics: dict[str, object]) -> dict[str, object]:
    profit = pct_number(metrics.get("Profit %", "0"))
    tim = pct_number(metrics.get("Time In Market %", "0"))
    max_dd = pct_number(metrics.get("Max DD %", "0"))
    cagr_projection = profit / (tim / 100.0) if tim else 0.0
    metrics["CAGR %"] = fmt_pct(profit)
    metrics["CAGR % Projection"] = fmt_pct(cagr_projection)
    metrics["TIMAR1"] = round(cagr_projection / max_dd, 2) if max_dd else ""
    return metrics


def build_final_selected_and_components():
    all_selected: list[pd.DataFrame] = []
    all_curve_series: dict[str, pd.Series] = {}
    all_trades_by_component: dict[str, pd.DataFrame] = {}

    for system_rank, (system_name, branches) in enumerate(longmod.SYSTEMS):
        selected, curve_series, trades_by_component = longmod.load_system_components(
            system_name, branches, system_rank
        )
        all_selected.append(selected)

        for component, curve in curve_series.items():
            combined_component = f"{system_name} | {component}"
            all_curve_series[combined_component] = curve.rename(combined_component)

        for component, trades in trades_by_component.items():
            combined_component = f"{system_name} | {component}"
            frame = trades.copy()
            frame["component"] = combined_component
            all_trades_by_component[combined_component] = frame

    final_selected = (
        pd.concat(all_selected, ignore_index=True)
        .sort_values(["entry_date", "system_rank", "branch_rank", "exit_date", "condition"])
        .drop_duplicates(subset=["entry_date"], keep="first")
        .reset_index(drop=True)
    )
    final_selected["raw_condition"] = final_selected["condition"]
    final_selected["component"] = final_selected.apply(
        lambda r: f"{r['system_name']} | {r['component']}", axis=1
    )
    final_selected["trade_id"] = final_selected.apply(
        lambda r: f"{r['system_name']}__{r['component']}__"
        f"{int(str(r['trade_id']).rsplit('__', 1)[1])}",
        axis=1,
    )
    return final_selected, all_curve_series, all_trades_by_component


def summarize_year(
    year: int,
    condition: str,
    selected: pd.DataFrame,
    curves: dict[str, pd.Series],
    trades_by_component: dict[str, pd.DataFrame],
    spy: pd.Series,
) -> dict[str, object]:
    unique_trade_count = len(selected)
    eq, trades, invested = longmod.build_portfolio(condition, selected, curves, trades_by_component)
    start = pd.Timestamp(year=year, month=1, day=1)
    end = min(pd.Timestamp(year=year, month=12, day=31), pd.Timestamp(eq.index[-1]))
    metrics = longmod.summarize_system_slice_full("Year", eq, invested, trades, spy, start, end)
    if metrics is None:
        row = {col: "" for col in OUTPUT_COLUMNS}
        row["Year"] = year
        row["Condition"] = condition
        row["ETFs Traded"] = etfs_traded(selected)
        row["Exit"] = "QS / RSI"
        row["Total Trades"] = unique_trade_count
        return row

    metrics = use_profit_as_cagr(metrics)
    row = {
        "Year": year,
        "Condition": condition,
        "Period Start": metrics["Period Start"],
        "Period End": metrics["Period End"],
        "ETFs Traded": etfs_traded(selected),
        "Exit": "QS / RSI",
        "TIMAR1": metrics["TIMAR1"],
        "Max DD %": metrics["Max DD %"],
        "SPY Max DD": metrics["SPY Max DD"],
        "Time In Market %": metrics["Time In Market %"],
        "Time In Cash%": metrics["Time In Cash%"],
        "Total Trades": unique_trade_count,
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
    return {key: clean(value) for key, value in row.items()}


def summarize_total(
    condition: str,
    selected: pd.DataFrame,
    curves: dict[str, pd.Series],
    trades_by_component: dict[str, pd.DataFrame],
    spy: pd.Series,
    yearly_rows: list[dict[str, object]],
) -> dict[str, object]:
    eq, trades, invested = longmod.build_portfolio(condition, selected, curves, trades_by_component)
    start = pd.Timestamp(f"{START_YEAR}-01-01")
    end = min(pd.Timestamp(f"{END_YEAR}-12-31"), pd.Timestamp(eq.index[-1]))
    metrics = longmod.summarize_system_slice_full("Total", eq, invested, trades, spy, start, end)

    row = {col: "" for col in OUTPUT_COLUMNS}
    row.update(
        {
            "Year": f"{START_YEAR}-{END_YEAR}",
            "Condition": condition,
            "ETFs Traded": etfs_traded(selected),
            "Exit": "QS / RSI",
            "Total Trades": len(selected),
        }
    )
    if metrics is None:
        return row

    metrics = use_profit_as_cagr(metrics)
    metric_map = {
        "Period Start": "Period Start",
        "Period End": "Period End",
        "TIMAR1": "TIMAR1",
        "SPY Max DD": "SPY Max DD",
        "Time In Market %": "Time In Market %",
        "Time In Cash%": "Time In Cash%",
        "AVG Holding Period": "AVG Holding Period",
        "Max Holding Period": "Max Holding Period",
        "CAGR %": "CAGR %",
        "CAGR % Projection": "CAGR % Projection",
        "Return $": "Return $",
        "SPY Profit %": "SPY Profit %",
        "Trade EFF x CAGR 100%": "Trade EFF x CAGR 100%",
        "W% x AVG P&L%\n(Trade Eff)": "W% x PL%\n(Trade Eff)",
        "Win %": "Win %",
        "AVG P&L %": "AVG P&L %",
        "Return / Drawdown (CALMAR)": "Return / Drawdown (CALMAR)",
        "Reward to Risk Ratio": "Reward to Risk Ratio",
        "Average Profit Per Trade %": "Average Profit Per Trade %",
        "Avg Winning Trade %": "Avg Winning Trade %",
        "Profit %": "Profit %",
    }
    for output_col, metric_col in metric_map.items():
        row[output_col] = metrics[metric_col]

    highest_yearly_dd = max((pct_number(r["Max DD %"]) for r in yearly_rows), default=0.0)
    row["Max DD %"] = fmt_pct(highest_yearly_dd)
    cagr_projection = pct_number(row["CAGR % Projection"])
    row["TIMAR1"] = round(cagr_projection / highest_yearly_dd, 2) if highest_yearly_dd else ""
    return {key: clean(value) for key, value in row.items()}


def main() -> int:
    selected, curves, trades_by_component = build_final_selected_and_components()
    selected = selected[
        (pd.to_datetime(selected["entry_date"]) >= pd.Timestamp(f"{START_YEAR}-01-01"))
        & (pd.to_datetime(selected["entry_date"]) <= pd.Timestamp(f"{END_YEAR}-12-31"))
    ].copy()
    selected["dd_bucket"] = selected["raw_condition"].map(
        lambda condition: "Max 20% IS DD Branches"
        if condition in MAX20_IS_DD_CONDITIONS
        else "Above 20% IS DD Branches"
    )

    bucket_counts = selected["dd_bucket"].value_counts().to_dict()
    print(f"Full System unique trades: {len(selected)}", flush=True)
    print(f"Max 20% IS DD branches: {bucket_counts.get('Max 20% IS DD Branches', 0)}", flush=True)
    print(f"Above 20% IS DD branches: {bucket_counts.get('Above 20% IS DD Branches', 0)}", flush=True)

    spy = longmod.opt.load_spy_benchmark()
    yearly_rows: list[dict[str, object]] = []
    groups = [
        ("Full System", selected),
        ("Max 20% IS DD Branches", selected[selected["dd_bucket"] == "Max 20% IS DD Branches"].copy()),
        ("Above 20% IS DD Branches", selected[selected["dd_bucket"] == "Above 20% IS DD Branches"].copy()),
    ]

    for year in range(END_YEAR, START_YEAR - 1, -1):
        for condition, frame in groups:
            year_frame = frame[
                (pd.to_datetime(frame["entry_date"]) >= pd.Timestamp(year=year, month=1, day=1))
                & (pd.to_datetime(frame["entry_date"]) <= pd.Timestamp(year=year, month=12, day=31))
            ].copy()
            yearly_rows.append(summarize_year(year, condition, year_frame, curves, trades_by_component, spy))
        yearly_rows.append({col: "" for col in OUTPUT_COLUMNS})

    if yearly_rows and not any(yearly_rows[-1].values()):
        yearly_rows.pop()

    total_rows: list[dict[str, object]] = []
    for condition, frame in groups:
        condition_years = [
            row for row in yearly_rows if row.get("Condition") == condition
        ]
        total_rows.append(
            summarize_total(
                condition, frame, curves, trades_by_component, spy, condition_years
            )
        )
    total_rows.append({col: "" for col in OUTPUT_COLUMNS})
    rows = total_rows + yearly_rows

    pd.DataFrame(rows, columns=OUTPUT_COLUMNS).to_csv(OUTPUT, index=False, encoding="utf-8-sig")
    print(f"Wrote {OUTPUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
