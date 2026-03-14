# Dynamic Soft-Thresholding for LASSO (House Prices)

## Project Structure
- src/: algorithms and utilities
- data/: datasets 
- outputs/: experiment results, plots
- reports/: narrative summaries
- notebooks/: optional exploratory work



## Phases
1. Literature Review: summary in reports/literature_review.md
2. Mathematical Formulation: documented in reports/mathematical_model.md
3. Baseline Implementation: PGD, FISTA modules in src.
4. Proposed Adaptive Method: dynamic soft-thresholding proximal gradient in src/algorithms.py
5. Experimental Evaluation: run experiments/run_experiments.py (House Prices dataset).
6. Visualization: plots saved in outputs/.

## Quickstart
`ash
python experiments/run_experiments.py
`
Outputs: loss curves, sparsity/runtime comparison, and metrics for House Prices in outputs/ plus summary in reports/summary.md.
If OpenML download is blocked, place Kaggle House Prices 	rain.csv at data/house_prices.csv (must contain SalePrice column) and rerun.
