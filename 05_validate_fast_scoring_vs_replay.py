from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import corrected_backtester as cb


def number(value: object) -> float:
    text = str(value).replace("%", "").replace("$", "").replace(",", "").strip()
    if not text:
        return 0.0
    return float(text)


def detailed_is_metrics(config: dict, condition: str) -> dict[str, float]:
    capital = float(config["capital"])
    match = cb.CONDITION_RE.fullmatch(condition)
    if not match:
        raise ValueError(f"Bad condition: {condition}")
    period, ticker, threshold = match.groups()
    branch = cb.Branch(ticker=ticker, period=int(period), threshold=int(threshold))
    price = cb.load_price(config, ticker)
    is_df = price[pd.to_datetime(price["Date"]) <= pd.Timestamp(config["is_end"])].copy()
    curve, trades = cb.replay_branch(config, branch, is_df)
    equity = capital + curve
    invested = pd.Series(0.0, index=equity.index)
    for _, trade in trades.iterrows():
        mask = (invested.index > trade["entry_date"]) & (invested.index <= trade["exit_date"])
        invested.loc[mask] = 100.0
    metrics = cb.summarize_equity(
        "IS",
        equity,
        invested,
        trades,
        equity * 0 + capital,
        equity.index[0],
        equity.index[-1],
        capital,
    )
    pnl = pd.to_numeric(trades.get("pnl_pct", pd.Series(dtype=float)), errors="coerce").fillna(0.0)
    win_pct = float((pnl > 0.0).mean()) * 100.0 if len(pnl) else 0.0
    return {
        "IS Profit %": number(metrics.get("Profit %", "")),
        "IS CAGR Projection": number(metrics.get("Brian's CAGR % Projection", "")),
        "IS TIMAR1": float(metrics.get("TIMAR1", 0.0) or 0.0),
        "IS Win %": win_pct,
        "IS Max DD %": number(metrics.get("Max DD %", "")),
        "IS Total Trades": int(number(metrics.get("Total Trades", ""))),
        "IS Time In Market %": number(metrics.get("Brian's Time In Market %", "")),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate fast branch scoring against detailed replay.")
    parser.add_argument("--config", default="config/system_config.json")
    parser.add_argument("--branch-pool", default="outputs/lev_only_branch_pool_corrected.csv")
    parser.add_argument("--output", default="outputs/05_fast_scoring_vs_replay_audit.csv")
    parser.add_argument("--tolerance", type=float, default=0.15)
    args = parser.parse_args()

    config = cb.load_config(Path(args.config))
    repo = Path(config["_repo_root"])
    frame = pd.read_csv(repo / args.branch_pool, dtype=str, keep_default_na=False)
    rows: list[dict[str, object]] = []
    failures = 0

    for index, row in frame.iterrows():
        condition = str(row["Condition"])
        detailed = detailed_is_metrics(config, condition)
        out = {"Condition": condition}
        row_failed = False
        for metric, replay_value in detailed.items():
            fast_value = number(row.get(metric, ""))
            diff = fast_value - replay_value
            if metric == "IS Total Trades":
                failed = int(fast_value) != int(replay_value)
            else:
                failed = abs(diff) > args.tolerance
            row_failed = row_failed or failed
            out[f"Fast {metric}"] = fast_value
            out[f"Replay {metric}"] = replay_value
            out[f"Diff {metric}"] = diff
        out["Status"] = "FAIL" if row_failed else "PASS"
        failures += int(row_failed)
        rows.append(out)
        if (index + 1) % 50 == 0 or index + 1 == len(frame):
            print(f"[AUDIT {index + 1}/{len(frame)}] failures={failures}", flush=True)

    output = repo / args.output
    pd.DataFrame(rows).to_csv(output, index=False, encoding="utf-8-sig")
    print(f"Audited branches: {len(frame)}")
    print(f"Failures: {failures}")
    print(f"Wrote {output}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
