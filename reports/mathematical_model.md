# Mathematical Model (Phase 2)
Objective: minimize 0.5 ||Xw - y||_2^2 + λ ||w||_1.
Gradient of smooth part g(w)=0.5||Xw-y||^2 is ∇g(w)=X^T(Xw - y).
Proximal operator for h(w)=λ||w||_1: soft-thresholding S_{λ}(w_i)=sign(w_i) max(|w_i|-λ, 0).
Dynamic soft-thresholding (ours): use per-coordinate threshold τ_i = λ·(1 + α/(|w_i^{k}|+ϵ))·step_size so small coefficients get larger shrinkage (aggressive pruning) and large coefficients get milder shrinkage (fine-tuning correlated signals).
Update step: w^{k+1} = S_{τ}(w^k - step_size·∇g(w^k)).
Convergence: relative change ||w^{k+1}-w^k|| / max(1,||w^k||) < tol or max iterations.
