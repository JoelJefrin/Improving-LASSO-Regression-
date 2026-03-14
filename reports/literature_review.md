# Literature Review (Phase 1)
- LASSO regression: sparsity-inducing L1 penalty; struggles with multicollinearity common in real-estate features (e.g., neighborhoods, quality scores).
- Proximal gradient methods: handle composite objectives f(x)=g(x)+h(x) with smooth g, proximable h; soft-thresholding prox enables feature pruning.
- FISTA: accelerates PGD with Nesterov momentum, O(1/k^2) convergence for convex problems.
- Adaptive / dynamic proximal methods: scaling thresholds using iterate-dependent information (subgradient magnitude, coefficient size) can prune aggressively early while relaxing shrinkage on persistent coefficients, aiding correlated groups.

Identified gap: Static λ in PGD/FISTA shrinks correlated predictors uniformly, causing under-fit. Dynamic soft-thresholding that scales per-coordinate by subdifferential/|w| can yield earlier pruning of noise while preserving correlated signals.

Baseline: Standard PGD and FISTA with fixed λ; sklearn Ridge and LASSO as external references on House Prices (OpenML 42165).
