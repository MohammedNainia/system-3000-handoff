# Reconciliation data (Hassan's run, causal 1/N)

Raw output from my run of this pipeline with the causal entry-day fix applied
(see the one-line change in `dependencies/build_leverage_etfs_combos_same_layout_new_branches.py`).
Headline: **CAGR 16.4%, max DD −84.7%**, final $224,329 from $100,000
(trough $15,325 on 2020-03-23). A QuantConnect daily backtest of the same trade
list independently gives 17.0% / −84.7%.

## Conventions used (all four must match before the curves can)

1. **Activation** — entry at day D's close: $0 P&L on D, joins P&L *and* the
   1/N divisor on D+1 (`index > entry_date`). The exit day's move is counted.
2. **Sizing** — one pool, fixed **$100k notional for the whole backtest**,
   split 1/N across open trades, re-split daily. Never scaled by current
   equity (no compounding of bet size).
3. **Equity** — marked to market daily (adjusted close-to-close);
   equity = 100,000 + cumulative daily $ P&L.
4. **Drawdown** — daily close equity only: `min(equity / cummax − 1)`.

## Files

- `hassan_trades_688.csv` — all 688 selected trades (166 run at 2x):
  trade_id, condition, ticker, entry/exit date, entry/exit adjusted close,
  leverage, pnl % and pnl $ per $100k branch (at applied leverage), exit reason.
- `hassan_equity_daily.csv` — every session 2019-12-31 → 2025-04-25:
  date, n_open, daily_pnl, equity, active trade ids. Diff your curve against
  `daily_pnl` to find the first day that drifts.

## Sanity anchor: Mon 2020-03-16

Two trades live (19d RSI UPRO LT37, 21d RSI TECL LT40, both 2x); one new trade
(14d RSI TECL LT33) bought at that close. Day P&L =
(UPRO −27,030 + TECL −36,164) ÷ **2** = **−31,594.86**. If your run books
−21,063 that day, the entry-day trade is still inside your divisor (÷3).
