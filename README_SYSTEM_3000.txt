SYSTEM 3000 HANDOFF
===================

Purpose
-------
This folder contains the scripts and inputs used to reproduce the System 3000 trade log.
Only the two numbered scripts need to be opened/run directly. Helper code is inside the dependencies folder.

System 3000 Rules
-----------------
Original ETFs Only
Lev + Non-Lev ETFs

IS CAGR Projection >= 60%
IS TIMAR1 >= 2 strictly on non-lev ETF branches only
2x overlay on selected non-lev ETF trades only when:
- IS CAGR Projection >= 60%
- IS Max DD <= 12%

QS/RSI Exit
No MA
1 Trade Per Day
Selection: Highest IS CAGR Projection
$100k fixed total capital per selected trade

Current Backtest Counts
-----------------------
1 Trade Per Day: 707 unique selected trades
Whole branch pool: 2,209 branches
Actually traded branches: 304
Selected trades receiving 2x overlay: 179
Actually traded 2x non-lev branches: 81
Overlapping signals counted: 71,537

Run Order
---------
1. Run:
   python 01_build_system3000_trade_log.py

   Output:
   System 3000 - Original ETFs TIMAR2 NonLev 2x CAGR60 ISDD12 Months Days.csv

2. Run:
   python 02_extract_system3000_branch_lists.py

   Outputs:
   System 3000 - Whole System Branches.txt
   System 3000 - Actually Traded Branches.txt
   System 3000 - Actually Traded 2x NonLev Branches.txt

Important Branch List Meaning
-----------------------------
System 3000 - Whole System Branches.txt
Use this list for the live system. It contains all 2,209 branches in the System 3000 rule set.

System 3000 - Actually Traded Branches.txt
This is only the 304 branches that were selected at least once during the 2020-2026 backtest.
Do not use only this list for live trading because that would use hindsight from the OOS period.

System 3000 - Actually Traded 2x NonLev Branches.txt
This is only the 81 actually traded non-lev branches that received the 2x overlay in the backtest.

Notes For Running
-----------------
The scripts expect the same local price-data environment used by the original QM backtester.
This handoff includes the branch source CSV and volume CSVs, but not the full historical price database.
To run on another machine, put historical price CSVs in a local data folder or set RUN_DATA_DIR to the folder containing the price CSVs.
The same input CSVs are also mirrored inside dependencies because some legacy helper modules read files relative to their own location.

Required Python packages include pandas and numpy.

Example
-------
From inside this folder:

python 01_build_system3000_trade_log.py
python 02_extract_system3000_branch_lists.py
