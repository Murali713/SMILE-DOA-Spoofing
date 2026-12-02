#!/bin/bash
# Reproduces every number, figure and table of the paper from scratch.
# Results are written to ../results, figures and tables to ../tex.
# Runtime: a few hours on 2 cores; scales down with more cores.
# All Monte Carlo trials use fixed per-job seeds, so results do not depend on the core count.
set -e
cd "$(dirname "$0")"
python3 verify_theory.py          # numerical check of every theorem, lemma, proposition and of eq. (vc)
python3 exp.py                    # reference and classical baselines: main table and all sweeps
python3 exp_anm.py                # ANM-AS (gridless atomic norm) on the identical trials
python3 exp_new.py                # recent coherent-source baselines (Pavel 2026, Pote-Rao 2023, Hoang-Lee 2022)
python3 exp2.py                   # baselines under the adaptive attacker, array size, beyond the boundary
python3 exp_smile.py              # SMILE on the identical trials of every experiment (stores its parts)
python3 finalize_smile.py         # final SMILE combination -> results/smile__*.npz (and kappa sensitivity)
python3 ablate2.py                # ablation of SMILE (common trials)
python3 lecam_bound.py adapt      # two-point lower bound for the adaptive attacker (Appendix E)
python3 make_results.py           # Tables III-IV and numbers.tex used by the manuscript
python3 make_overview.py          # Table II (overview of all cells and twelve baselines)
python3 phase_grid.py             # attack phase diagram (exact covariances)
python3 selfcheck.py              # SMILE's predicted vs actual RMSE in every cell
python3 compare_cells.py          # cell-by-cell significance against the best baseline (results/cell_comparison.csv)
python3 make_textnums.py          # every number quoted in the text of Section VII (tex/numbers_text.tex)
python3 audit_baselines.py A B C D E   # verification of every baseline implementation (results/baseline_verification.txt)
python3 bench_time.py             # run times on one core; run on an otherwise idle machine
python3 fig_method.py             # Fig. 1 (SMILE on one real trial)
python3 fig_theory.py             # Fig. 2 (theory against exact computation)
python3 fig_phase.py              # Fig. 4 (attack phases, trust or distrust)
python3 fig_errdist.py            # Fig. 5 (error distributions under attack)
python3 fig_results.py            # Fig. 6 (adaptive-attacker maps)
python3 fig_cert.py               # Fig. 7 (reliability of SMILE's outputs)
echo "Done. Compile ../tex/main.tex (pdflatex, bibtex, pdflatex x2)."
