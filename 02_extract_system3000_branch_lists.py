from __future__ import annotations

import csv
from pathlib import Path
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parent
DEPS = ROOT / "dependencies"
MB_SCRIPTS = ROOT.parent / "Automation Code" / "MB Systems" / "matrix_bt" / "scripts"
if str(MB_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(MB_SCRIPTS))
if str(DEPS) not in sys.path:
    sys.path.insert(0, str(DEPS))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import build_69etf_direct_min30profit_min3timar_branches as universe


BRANCH_SOURCE = ROOT / "69etf_direct_min60_is_cagr_projection_no_timar_branch_list.csv"
TRADE_LOG = ROOT / "System 3000 - Original ETFs TIMAR2 NonLev 2x CAGR60 ISDD12 Months Days.csv"

WHOLE_SYSTEM_OUT = ROOT / "System 3000 - Whole System Branches.txt"
TRADED_OUT = ROOT / "System 3000 - Actually Traded Branches.txt"
TRADED_2X_OUT = ROOT / "System 3000 - Actually Traded 2x NonLev Branches.txt"


def number(value: object) -> float:
    text = str(value).replace("%", "").replace("$", "").replace(",", "").strip()
    return float(text) if text else 0.0


def load_trade_log_branches() -> list[str]:
    branches: list[str] = []
    seen: set[str] = set()
    with TRADE_LOG.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.reader(handle):
            if len(row) > 1 and " RSI " in row[1]:
                condition = row[1].strip()
                if condition and condition not in seen:
                    seen.add(condition)
                    branches.append(condition)
    return branches


def write_lines(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def main() -> int:
    if not BRANCH_SOURCE.exists():
        raise FileNotFoundError(BRANCH_SOURCE)
    if not TRADE_LOG.exists():
        raise FileNotFoundError(TRADE_LOG)

    frame = pd.read_csv(BRANCH_SOURCE, dtype=str, keep_default_na=False)
    frame["Ticker"] = frame["Ticker"].astype(str).str.upper()

    leveraged = set(universe.LONG_LEVERAGED)
    frame = frame[frame["Ticker"].isin(leveraged) | frame["IS TIMAR1"].map(number).ge(2.0)].copy()
    frame = frame.drop_duplicates("Condition", keep="first")

    whole_system = frame["Condition"].astype(str).tolist()
    traded = load_trade_log_branches()

    eligible_2x = frame[
        (~frame["Ticker"].isin(leveraged))
        & frame["IS CAGR Projection"].map(number).ge(60.0)
        & frame["IS Max DD %"].map(number).le(12.0)
    ]
    eligible_2x_set = set(eligible_2x["Condition"].astype(str))
    traded_2x = [condition for condition in traded if condition in eligible_2x_set]

    write_lines(WHOLE_SYSTEM_OUT, whole_system)
    write_lines(TRADED_OUT, traded)
    write_lines(TRADED_2X_OUT, traded_2x)

    print(f"Whole system branch pool: {len(whole_system)} -> {WHOLE_SYSTEM_OUT}")
    print(f"Actually traded branches: {len(traded)} -> {TRADED_OUT}")
    print(f"Actually traded 2x non-lev branches: {len(traded_2x)} -> {TRADED_2X_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
