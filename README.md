# System 3000 Corrected Backtester

Clean handoff repo for the corrected ETF backtesting logic.

## What This Implements

- LT RSI branch entries only.
- QS/RSI exit, whichever comes first.
- No moving average filter.
- IS period ends on `2019-12-31`.
- OOS starts on `2020-01-01`.
- Branch selection uses corrected IS CAGR Projection.
- Portfolio selection keeps one new selected branch per entry day: highest corrected IS CAGR Projection.
- Open trades can overlap after entry; the portfolio uses one fixed `$100k` pool split equally across currently open trades each day.
- Entry is at signal day close, so the entry day gets no allocation and no P&L.
- Exit day is counted.
- Position size is fixed notional; it does not compound with equity.
- Drawdown is calculated from daily close equity.
- Same-day exit/re-entry is disabled by default.

For the plain-English explanation of what changed after Hassan's feedback, see:

`CORRECTED_BACKTEST_LOGIC_NOTES.txt`

## ETF Groups

The config has three groups:

- `leveraged`
- `nonlev_old`
- `nonlev_new`

The no-header ticker files are:

- `tickers/leveraged.txt`
- `tickers/nonlev_old.txt`
- `tickers/nonlev_new.txt`

Edit `config/system_config.json` to change filters, groups, or accounting settings.

## Filter Order

`01_build_branch_pool.py` applies filters in this order:

1. Ticker universe from the selected no-header txt files.
2. Ticker start date must be before `started_before`.
3. Ticker IS last-20-trading-day average volume must be at least `min_is_last20_avg_volume`. Default is `0`, meaning no volume filter.
4. Branch must have at least `min_is_trades` in sample.
5. Branch corrected IS CAGR Projection must be at least `min_is_cagr_projection`.

The ticker screening audit is written next to the branch pool as:

`outputs/01_branch_pool_corrected_ticker_screening.csv`

## Run

From this folder:

```powershell
python .\00_download_data.py --groups leveraged nonlev_old nonlev_new
python .\01_build_branch_pool.py --groups leveraged nonlev_old nonlev_new --output outputs/01_branch_pool_corrected.csv
python .\02_build_portfolio.py --branch-pool outputs/01_branch_pool_corrected.csv --prefix system_corrected
python .\03_export_traded_branch_metrics.py --selected outputs/system_corrected_selected_signals.csv --output outputs/03_traded_branch_metrics.csv
python .\04_validate_outputs.py --selected outputs/system_corrected_selected_signals.csv --trades outputs/system_corrected_selected_trades.csv
```

Or run:

```powershell
.\run_all.ps1
```

## Main Outputs

- `data/{TICKER}.csv`
- `outputs/01_branch_pool_corrected.csv`
- `outputs/system_corrected_filtered_branch_pool.csv`
- `outputs/system_corrected_selected_signals.csv`
- `outputs/system_corrected_selected_trades.csv`
- `outputs/system_corrected_yearly.csv`
- `outputs/system_corrected_equity_curve.csv`
- `outputs/03_traded_branch_metrics.csv`

## Data Dependency

By default, the repo reads local price CSVs from its own folder:

`data/`

Use `00_download_data.py` to populate that folder from Yahoo Finance through `yfinance`.

The downloader skips existing CSVs by default. Use `--force` to redownload.
