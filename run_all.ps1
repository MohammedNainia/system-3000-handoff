$ErrorActionPreference = "Stop"

python ".\00_download_data.py" --groups leveraged nonlev_old nonlev_new
python ".\01_build_branch_pool.py" --groups leveraged nonlev_old nonlev_new --output "outputs/01_branch_pool_corrected.csv"
python ".\02_build_portfolio.py" --branch-pool "outputs/01_branch_pool_corrected.csv" --prefix "system_corrected"
python ".\03_export_traded_branch_metrics.py" --selected "outputs/system_corrected_selected_signals.csv" --output "outputs/03_traded_branch_metrics.csv"
python ".\04_validate_outputs.py" --selected "outputs/system_corrected_selected_signals.csv" --trades "outputs/system_corrected_selected_trades.csv"
