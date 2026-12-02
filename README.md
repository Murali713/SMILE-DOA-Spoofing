# SMILE: Spoofer-Marginalized Integrated-Likelihood DOA Estimation Under Coherent Spoofing

Code and per-trial results for the manuscript *"Integrate Out the Spoofer: Vulnerability Laws, Identifiability Limits, and Marginalized-Likelihood DOA Estimation Under Coherent Spoofing"* (Murali Krishna B, V V Satyanarayana S, Chella Ram G, Baboji K, Shaik Ahmadsaidulu, L P Ashok G), submitted to the IEEE Transactions on Signal Processing.

The repository contains the proposed estimator (SMILE), all twelve baselines, every Monte Carlo driver, the stored per-trial errors of all 13 methods, and the scripts that regenerate every figure, table and number of the manuscript.

## Layout

| Folder | Content |
|---|---|
| `code/` | SMILE (`il.py`), baselines (`core.py`, `baselines2.py`, `anm.py`), Monte Carlo drivers (`exp*.py`), tables, figures and checks. Detailed file list, protocol and fairness notes: [`code/README.md`](code/README.md) |
| `tools/` | resumable extension of the Monte Carlo runs to more trials, merging, and a from-scratch reproducibility check (`check_repro.py`) |
| `results/` | per-trial results as three archives (see below) |

## Quick start

```bash
pip install -r code/requirements.txt
cd results && for z in *.zip; do unzip -o -q "$z" -d ..; done && cd ..   # restores results/*.npz
cd code
python3 verify_theory.py        # numerical check of every theorem (about one minute; prints ALL CHECKS PASSED)
python3 make_results.py         # Tables III-IV from the stored trials
python3 make_overview.py        # Table II (all 67 cells, 12 baselines)
python3 compare_cells.py        # cell-by-cell paired-bootstrap verdicts -> results/cell_comparison.csv
python3 heldout_check.py        # the same comparison on the trials generated after SMILE was frozen
python3 audit_baselines.py E    # every baseline retuned with hindsight against SMILE (uses the stored chunks)
```

Tables and LaTeX macro files are written to `tex/` (created automatically). `./run_all.sh` in `code/` re-runs every simulation from scratch (a few hours on two cores); all runs use fixed per-cell seeds, so a fresh run reproduces the stored files.

## Results archives

| Archive | Content |
|---|---|
| `results_part1_classical_baselines.zip` | per-trial errors of the eight classical baselines, CRBs, ablation, phase diagram, self-check, Le Cam bound, summaries, `cell_comparison.csv`, `baseline_verification.txt` |
| `results_part2_smile_recent_anm.zip` | per-trial errors and certificates of SMILE, and of the recent (Pavel-FBSS, FTMR-AS, StructCov-AS) and atomic-norm (ANM-AS) baselines |
| `results_baseline_verification_chunks.zip` | stored runs of every retuned baseline used by `audit_baselines.py` part E |

Trials per cell: 1000 for the main table and the power sweep, 300 for the adaptive attacker, 500 for the ablation, 150 for the array-size sweep and 200 for the other sweeps (27,000 trials over the 67 cells of Table II).

## Using SMILE on your data

```python
import numpy as np
from il import smile_estimate            # run from code/
R = X @ X.conj().T / X.shape[1]          # X: M x N snapshots of a half-wavelength ULA
omega_hat, info = smile_estimate(R, X.shape[1], return_all=True)
theta_hat = np.degrees(np.arcsin(omega_hat / np.pi))
print(theta_hat, info['P_attack'], info['gamma'])
```

## License

All rights reserved by the authors until a license is chosen. The code may be used to review and verify the manuscript.
