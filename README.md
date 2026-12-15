
# Two_Sided_Monotone_Iteration_for_ESRE

PyTorch implementation of the DeepBSDE solver for two-sided monotone iterative linear BSDE lower/upper bounds and Extended Stochastic Riccati Equations (ESREs) under nonnegative cone constraints.

Companion repository for the paper:  
**A Two-Sided Monotone Iteration for Extended Stochastic Riccati Equations: Convergence and Stability**  ([arXiv:2608.07977](https://arxiv.org/abs/2608.07977))
---

## Dependencies

Core training scripts require `torch` (PyTorch 1.13+ for `weights_only` checkpoint loading support), `numpy`, and `pandas`. Running the evaluation and plotting notebooks requires `matplotlib` and `jupyter`.


All 11 pretrained `.pt` checkpoint files (`lower_bsde1_checkpoint.pt` – `lower_bsde5_checkpoint.pt`, `upper_bsde1_checkpoint.pt` – `upper_bsde5_checkpoint.pt`, and `orig_esre_bsde_checkpoint.pt`) are hosted in **GitHub Releases** assets due to file size limits. Download them and place them under `checkpoints_and_evaluation/` for running out-of-sample checkpoint evaluations.

To reproduce training convergence plots and out-of-sample evaluations using the notebooks in `checkpoints_and_evaluation/`:

- `checkpoints_and_evaluation/plot_histories.ipynb`
- `checkpoints_and_evaluation/oos_evaluate_checkpoints.ipynb`

---

## Repository Structure

```text
├── ESREEquation.py                          # Bounded Jacobi dynamics, KKT cone operators, and BSDE/ESRE equations
├── FeedForwardNet.py                        # NonsharedModel and augmented-state IterativeNonsharedModel architectures
├── LinearBSDEMCInitializer.py               # Feynman-Kac Monte Carlo initial-pair estimator for linear BSDEs
├── BSDESolver.py                            # BSDESolver and chained IterativeBSDESolver training engines
├── main.py                                  # Training script
├── LICENSE                                  # Open-source license
└── checkpoints_and_evaluation/              # Training history CSVs and evaluation/plotting notebooks
    ├── lower_bsde1_history.csv ... lower_bsde5_history.csv
    ├── upper_bsde1_history.csv ... upper_bsde5_history.csv
    ├── orig_esre_bsde_history.csv
    ├── plot_histories.ipynb
    └── oos_evaluate_checkpoints.ipynb

```

---

## References

The DeepBSDE solver (`FeedForwardNet.py`, `BSDESolver.py`) builds upon the forward time-unrolled deep BSDE framework introduced in:

* Han, J., Jentzen, A., & E, W. (2018). *Solving high-dimensional partial differential equations using deep learning*. Proceedings of the National Academy of Sciences, 115(34), 8505–8510. (Original TensorFlow implementation: [frankhan91/DeepBSDE](https://github.com/frankhan91/DeepBSDE))


The Monte Carlo initial-pair estimator for linear BSDEs (`LinearBSDEMCInitializer.py`) combines the linear BSDE adjoint representation with discrete Brownian increment orthogonal projection schemes from:

* Zhang, J. (2004). *A numerical scheme for BSDEs*. The Annals of Applied Probability, 14(1), 459–488.
* Bouchard, B., & Touzi, N. (2004). *Discrete-time approximation and Monte-Carlo simulation of backward stochastic differential equations*. Stochastic Processes and their Applications, 111(2), 175–206.


```
