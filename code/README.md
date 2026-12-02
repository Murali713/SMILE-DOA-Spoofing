# SMILE: Spoofer-Marginalized Integrated-Likelihood DOA Estimation

Code for the paper *"Integrate Out the Spoofer: Vulnerability Laws, Identifiability Limits, and Marginalized-Likelihood DOA Estimation Under Coherent Spoofing"*.

Every number, figure and table in the paper is produced by the scripts below from fixed-seed Monte Carlo runs. Nothing is entered by hand: `make_results.py`, `make_overview.py`, `compare_cells.py` and `make_textnums.py` write the tables and the files of LaTeX macros (`numbers.tex`, `numbers_overview.tex`, `numbers_compare.tex`, `numbers_text.tex`), and the manuscript reads those files.

## Quick start

```bash
pip install -r requirements.txt
python3 verify_theory.py      # ~1 min: checks every analytical result (all PASS)
./run_all.sh                  # full reproduction (a few hours on 2 cores; faster with more)
```

Using the estimator on your own data:

```python
import numpy as np
from il import smile_estimate             # SMILE (Algorithm 1 of the paper)
R = X @ X.conj().T / X.shape[1]          # X: M x N snapshots of a half-wavelength ULA
omega_hat, info = smile_estimate(R, X.shape[1], return_all=True)
theta_hat = np.degrees(np.arcsin(omega_hat / np.pi))
print(theta_hat, info['P_attack'], info['gamma'])   # estimate, attack probability, margin to the identifiability boundary
```

The array model uses the centred steering vector `a(w) = exp(j w (m - (M-1)/2))`, with `w = pi sin(theta)`.

## Files

| File | Content |
|---|---|
| `il.py` | **SMILE**: `smile_estimate` (complete estimator), `smile_parts` (FB symmetrization, integrated-likelihood stages, coherent and uncorrelated absorbed fits), `smile_combine` (coherence test, Bayes factor, influence-function fusion, eq. (15)), `fusion_weight` (sandwich variances and covariance, eq. (14)) |
| `core.py` | simulation, exact covariances, MUSIC/root-MUSIC/ESPRIT, MDL, FBSS, Tyler, SBL, IAA, lifted ESPRIT (`ase`, Theorem 5), CRB under attack |
| `baselines2.py` | recent coherent-source baselines: `fbss_pavel` (Pavel, Zhang & Sun, 2026, 1-D reduction), `ftmr_as` (Hoang & Lee, 2022, model-based FTMR stage), `structcov_as` (Pote & Rao, 2023) |
| `anm.py` | gridless multiple-snapshot atomic-norm baseline (ANM-AS) |
| `verify_theory.py` | numerical verification of Theorems 1, 2, 4, 5, Corollary 1, Propositions 1, 2, Lemmas 2, 3 and of the fusion statistics (eq. (14)) |
| `exp.py`, `exp_anm.py`, `exp_new.py`, `exp2.py` | Monte Carlo runs of the baselines (results per job in `../results/*.npz`) |
| `exp_smile.py`, `finalize_smile.py` | SMILE on the identical trials: per-trial parts in `../results/parts__*.pkl`, final estimates in `../results/smile__*.npz` |
| `ablate2.py`, `lecam_bound.py` | ablation of SMILE; two-point lower bound for the adaptive attacker (Appendix E) |
| `eval_design.py` | per-cell comparison of SMILE variants with the baselines (paired bootstrap), used during design |
| `compare_cells.py` | cell-by-cell comparison of SMILE with the best of the twelve baselines (95% paired bootstrap interval of the RMSE ratio, verdict win/tie/loss); writes `../results/cell_comparison.csv` |
| `make_textnums.py` | every number quoted in the text of the results section (`../tex/numbers_text.tex`), with its definition printed next to it |
| `audit_baselines.py` | verification of the baseline implementations: (A) exact recovery on noise-free covariances, (B) population limits under coherent replay, (C) attack-free efficiency, (D) solver accuracy (SCS against CLARABEL; 5 against 30 majorization-minimization steps), (E) every baseline with its best setting per scenario chosen with hindsight against SMILE on common trials; report in `../results/baseline_verification.txt`, macros in `../tex/numbers_verify.tex` |
| `heldout_check.py` | cell-by-cell comparison on the trials generated after the SMILE code was frozen (trials 301-1000 of the main table and power sweep, 101-300 of the adaptive attacker) |
| `bench_time.py` | run time per estimate on one core (`../tex/numbers_time.tex`); run it on an otherwise idle machine |
| `fig_*.py`, `phase_grid.py`, `selfcheck.py`, `make_results.py`, `make_overview.py`, `rio.py`, `fig_results_io.py` | figures, tables and their data loaders |
| `figstyle.py`, `paths.py` | plotting style (colour-blind-safe palette) and repository-relative paths |

## Paper item → script

| Paper item | Script |
|---|---|
| Fig. 1 (SMILE on one real trial) | `fig_method.py` |
| Fig. 3 (swap converse) | TikZ source in `../tex/tikz/` |
| Fig. 2 (theory against exact computation) | `fig_theory.py` |
| Fig. 4 (attack phase diagram) | `phase_grid.py`, `fig_phase.py` |
| Fig. 5 (error distributions under attack) | `fig_errdist.py` |
| Fig. 6 (adaptive-attacker maps) | `fig_results.py` |
| Fig. 7 (reliability of SMILE's outputs) | `selfcheck.py`, `fig_cert.py` |
| Table II (overview), `numbers_overview.tex` | `make_overview.py` (all cells, twelve baselines; ANM-AS from `exp_anm.py`) |
| Tables III-IV, `numbers.tex` | `make_results.py` (data from `exp*.py`, `finalize_smile.py`, `ablate2.py`, `lecam_bound.py`) |
| Cell-by-cell significance, `numbers_compare.tex` | `compare_cells.py` |
| Numbers in the text of Section VII, `numbers_text.tex` | `make_textnums.py` |
| Baseline verification, `numbers_verify.tex` | `audit_baselines.py` |
| Run times (Section VI), `numbers_time.tex` | `bench_time.py` |

All figures are drawn at their printed width (3.487 in or 7.14 in) and included at scale 1; every label,
tick and sub/superscript is 10 pt, the size of the manuscript text (`figstyle.py`).  The categorical palette
was checked for lightness, chroma, colour-vision-deficiency separation and contrast.

## Protocol

M = 16, N = 200, SNR = 10 dB and theta_0 = 10 deg unless stated otherwise. All methods see the same snapshots in every trial, because the seed of each job is `crc32("<experiment>/<key>")`. Each baseline that recovers several atoms is given the converse-optimal selection rule ("AS": the strongest atom is declared legitimate). The ANM regularization weight was set to its best value on the attack scenarios. The CRB under attack treats every spoofer parameter as unknown.

Trial counts per cell: 1000 for the main table and the power sweep, 300 for the adaptive attacker, 150 for the array-size sweep, 500 for the ablation and 200 for the other sweeps. Trial i of a cell is always the i-th draw of that cell's seeded generator, so a run with more trials extends a shorter run without changing its first trials (`../tools/extend_trials.py` and `../tools/extend_ablation.py` added trials in resumable chunks; `../tools/merge_trials.py` merged them). A fresh run of the drivers gives identical files. The only exceptions are StructCov-AS and ANM-AS, whose iterative solvers stop at a tolerance: their re-computed estimates agree with the stored ones to within about 1e-3 degrees, far below every reported difference. `../tools/check_repro.py` recomputes the last trials of four cells from scratch and prints the deviations.

## Fairness notes

- All methods see the same snapshots in every trial. Each multi-atom baseline is given the converse-optimal "strongest atom" rule, and the ANM-AS weight was tuned on the attack scenarios, both in favour of the baselines.
- The baselines are our implementations of the published methods: FTMR-AS uses the model-based reconstruction of Hoang and Lee without their deep-learning refinement, and Pavel-FBSS is the linear-array reduction of a planar-array method. StructCov-AS runs five majorization-minimization steps; `audit_baselines.py` part E repeats the main comparison with 30 steps and with the best setting of every baseline chosen with hindsight.
- SMILE was designed on the first 300 trials of each main-table and power-sweep cell (100 for the adaptive attacker). The code was then frozen, and the remaining trials were generated; `heldout_check.py` repeats the comparison on those trials alone and gives the same pattern of wins, ties and losses.
- `../results` holds every per-trial error, so all tables, figures and numbers can be rebuilt without re-running the simulations. The SMILE intermediate files (`parts__*.pkl`, about 150 MB) are needed only by `finalize_smile.py`, `selfcheck.py` and `eval_design.py`; `exp_smile.py` regenerates them.

## License

To be chosen by the authors before release (for example MIT or BSD-3-Clause).
