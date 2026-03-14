# Experimental Summary (House Prices theme)

Pending full run because the House Prices dataset could not be fetched automatically (network permissions blocked). Place Kaggle's train.csv as data/house_prices.csv or allow OpenML download, then run:
`ash
python experiments/run_experiments.py
`
The pipeline will compare:
- Proximal Gradient (fixed λ)
- FISTA
- Adaptive Proximal
- Dynamic Soft-Threshold (ours)
- sklearn LASSO
- sklearn Ridge
Outputs will be written to outputs/ (metrics_house.csv, loss/runtime plots, summary.json).
