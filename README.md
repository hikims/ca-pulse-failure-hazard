# Noise-induced failure of calcium pulses near a fold: code and numerical results

C++ programs, Python analysis and figure scripts, and stored numerical results for the manuscript

> M. Kim, "Predicting noise-induced failure of calcium pulses from deterministic computations: a normal-form
> hazard validated against channel-level and rare-event simulations" (2026).

The paper studies travelling IP3/Ca2+ pulses in one space dimension near the fold where the pulse branch ends, with
receptor-channel noise on the gating variable H. It reduces the stochastic PDE to a one-dimensional normal form whose
coefficients come from deterministic computations only (Newton continuation, the slow eigenvalue and a
zero-frequency noise strength), predicts the failure hazard from that normal form, and compares the predictions with
direct simulations that resolve every channel (binomial channel updates) and with adaptive multilevel splitting for
small rates. The programs here produce every simulation, figure, table and number quoted in the paper and its
supplementary material (numbers with the prefix S below refer to the supplementary material).

## Contents

```
deterministic/
  rest_states/        model.py (reaction terms in Python), rest_check.py: homogeneous rest states at the parameter
                      values of the paper (Section 2.1)
  pulse_simulation/   pulse.cpp: direct simulation of the deterministic model, gives the starting pulse profiles
  continuation/       newton.cpp (+ gbsv.h, banded LU): travelling pulses by Newton's method, continuation in the
                      speed c with the pump amplitude alpha as unknown; Jacobian dumps; spectrum.py (eigenvalues)
stochastic/
  spde/               spde.cpp: the stochastic PDE (channel noise, moving window, failure detection, TBB over
                      trajectories); run_*.sh: every ensemble of the paper; binom_test.cpp: test of two binomial
                      samplers; results/: failure times of every trajectory (CSV) and the logs of the fold runs
  splitting/          ams.cpp: adaptive multilevel splitting (AMS) with the same channel-level simulator, for rates
                      down to 1e-9 (Sections 5.5 and 6.6, Algorithm S1); run_pilot*.sh (levels), run_valid.sh
                      (validation against direct simulation), run_tail.sh and queue_tail_more.sh (deep tail);
                      ams_analyse.py (pooled rates, comparison with direct simulation and with the predictor,
                      Table S3); results/: one CSV row per run
analysis/
  reduction/          normal-form coefficients (s0_branch.py), hazard of the normal form (hazard.py), estimators,
                      the fixed prediction rule (frozen_compare.py), planning and analysis of the test runs, the
                      error budget (ablation.py, Table 4), the second model (atri_*.py, Section 7); stored branch
                      sections (prof/, b9/prof/, b11/prof/, b12/prof/, atri/prof/), coefficient tables
                      (s0branch_b*.txt) and text outputs of the checks (audit/)
  cost/               timing of the routes to a failure rate (Table 3), including one AMS point
  kymograph/          space-time data of one failing pulse (Figures 3 and S1)
paper/                make_figures.py (Figures 2-8 and S1-S4), make_fig1_sketch.py (Figure 1), make_tables.py
                      (Tables 1, 2 and S1-S6), make_numbers.py (numbers quoted in Sections 3, 4, 6 and 8),
                      figstyle.py and figcheck.py (figure style and a check for overlapping text and lines)
records/              text records read by the scripts: the predictions fixed before the test runs
                      (BLIND_B11_PREDICTIONS.txt, BLIND_EPS1500_PREDICTIONS.txt, ATRI_PREDICTIONS.txt with its
                      SHA-256 hash, ATRI_ANALYSIS_RULES.txt, ATRI_PRED_TABLE.txt), rate convergence
                      (CONV_RESULTS.txt), replicate batches (REPLICATE_RESULTS.txt) and the ratio of simulated to
                      predicted rates by channel density (RATIO_BY_RHO.txt)
```

The records fixed in advance are stored exactly as they were written before the runs, so two paths inside them
follow the folder names of the working copy in which they were written: the job file named in
BLIND_EPS1500_PREDICTIONS.txt is now `stochastic/spde/blind_eps1500_jobs.txt`, and the file hashed in
ATRI_PREDICTIONS.sha256 is now `records/ATRI_PREDICTIONS.txt` (check with
`shasum -a 256 records/ATRI_PREDICTIONS.txt`).

## Requirements

- g++ with C++17 and oneTBB (used: g++ 11.4 and oneTBB 2021.5 on Ubuntu 22.04, two Xeon Platinum 8558 = 96 physical
  cores, 192 hardware threads). The Newton program needs no TBB and no LAPACK (gbsv.h is a translation of the LAPACK
  routines dgbtf2 and dgbtrs).
- Python 3 with numpy and scipy for the analysis (used: Python 3.10.12, numpy 2.2.6, scipy 1.15.3 on the server;
  Python 3.13.5, numpy 2.3.5, scipy 1.17.0, matplotlib 3.10.8 on the desktop computer (Mac Studio, Apple M3 Ultra)
  that drew the figures).
- For the figures: matplotlib, a LaTeX installation (text is set with `text.usetex`) and `pdftops` (poppler) for
  the EPS files.
- The C++ sources are formatted with clang-format (`.clang-format` at the top of the repository).

## Build

```bash
cd deterministic/pulse_simulation && g++ -O3 -march=native -std=c++17 -o pulse pulse.cpp -ltbb
cd deterministic/continuation     && g++ -O3 -std=c++17 -o newton newton.cpp
cd stochastic/spde                && g++ -O3 -march=native -std=c++17 -o spde spde.cpp -ltbb
cd stochastic/spde                && g++ -O3 -std=c++17 -o binom_test binom_test.cpp -ltbb
cd stochastic/splitting           && g++ -O3 -march=native -std=c++17 -o ams ams.cpp -ltbb
```

## Figures, tables and numbers from the stored results

```bash
cd paper
python3 make_figures.py      # Figures 2-8 and S1-S4 -> paper/figures/*.pdf, *.eps (about one minute)
python3 make_fig1_sketch.py  # Figure 1
python3 make_tables.py       # Tables 1, 2 and S1-S6 -> paper/tables/*.tex
(cd ../analysis/reduction && python3 ablation.py)   # Table 4 (error budget) -> paper/tables/tab_budget.tex
python3 make_numbers.py      # numbers quoted in Sections 3, 4, 6 and 8
```

Table 3 (cost) is typed in the manuscript from `analysis/cost/results/cost.txt`. These scripts read only stored
files: the Newton branches (`deterministic/continuation/results/beta*/branch_dx=0.05_L=300.csv`), the coefficient
tables (`analysis/reduction/s0branch_b*.txt`), the failure times in `stochastic/spde/results/`, the AMS summaries in
`stochastic/splitting/results/`, the kymograph data in `analysis/kymograph/results/` and the files in `records/`.

## Full rerun

The order of the computations (each script states its usage in its first lines):

1. Pulse branches. `deterministic/continuation/run_beta10.sh` (beta = 10: starting pulses from the simulator,
   branches for dx = 0.05, 0.025, 0.0125 and L = 600, spectra, direct simulation from the unstable pulse) and
   `deterministic/continuation/run_beta.sh B` for B = 9, 11, 12. They write the branch tables stored here and the
   folders of saved profiles `results/betaB/prof/` (about 100 MB per beta, not stored; the SPDE runs take their
   initial pulse from them through `stochastic/spde/pick_prof.py`).
2. Normal-form coefficients. `analysis/reduction/run_s0_beta.sh B` writes the Jacobians at the stored branch
   sections and recomputes `s0branch_bB.txt` (lambda_1, g, S_eff along the branch).
3. Simulator folds and ensembles, in `stochastic/spde/`:

   | script | output folder(s) | used for |
   |---|---|---|
   | run_highrho.sh, run_detfold.sh, run_dtfold.sh, run_detfold2.sh, run_hbias.sh | results/high, detfold, dtfold, detfold2, hbias | noise-free fold of the simulator, its dependence on dt and on the H update, ghost passage |
   | run_folds_all.sh (calls run_beta_fold.sh, run_foldcheck.sh, run_foldgen.sh) | results/detfold_b*, foldcheck_b*, foldgen_* | own fold of the simulator for each beta and each convergence configuration |
   | run_fine.sh, run_highrho.sh | results/fine, high | chemical-Langevin failure rates (Section 8.2) |
   | run_binscan2.sh, run_longT.sh | results/binscan2, longT, dtrate | beta = 10 failure rates, binomial channels |
   | run_beta_scan.sh, run_rho1k.sh | results/betascan_b9, betascan_b12, rho1k_b* | beta = 9 and 12, extra rho = 1e3 points |
   | run_blind.sh | results/blind_b11 | beta = 11 test, predictions fixed beforehand (Section 6.5) |
   | run_conv.sh | results/conv_base, conv_dt, conv_dx, conv_L | rate convergence in dt, dx and L (Section 6.7) |
   | run_batch.sh extra_jobs.txt | results/conv_*_s*, blind_b11_s* | replicate batches with new seeds |
   | run_atri.sh | results/atri, atri_conv | second model (Section 7) |
   | run_varq.sh, run_varqbin.sh, run_varqbx.sh, run_split.sh, run_smallrho_split.sh | results/varq, varqbin, varqbx, split, srsplit | speed fluctuations and noise splitting (checks of the noise strength) |

   The job files (`beta_jobs.txt`, `rho1k_jobs.txt`, `blind_b11_jobs.txt`, `conv_jobs.txt`, `atri_jobs.txt`) were
   written by `beta_plan.py`, `rho1k_plan.py`, `blind_plan.py`, `conv_plan.py` and `atri_predict.py` in
   `analysis/reduction/`.
4. Analyses in `analysis/reduction/`: `blind_analyse.py`, `conv_analyse.py`, `replicate_analyse.py`,
   `ratio_by_rho.py` (summaries in `records/`), `hazard_constancy.py` (constant-hazard test), `fold_fits.py`
   (simulator folds with A fixed and free, ghost-passage coefficient), `seed_correlation.py` (check of the shared run
   seeds), `atri_analyse.py` (test of the second model against its fixed predictions) and the scripts imported by
   the paper scripts.
5. Splitting, in `stochastic/splitting/`: `run_pilot.sh` and `run_pilot_tail.sh` (pilot runs that fix the levels;
   the levels are written into the run scripts), `run_valid.sh ./ams 32 32 results/valid` (validation; 32 further
   runs with seed 31 in `results/valid_mac32` on the desktop computer), `run_tail.sh` and `queue_tail_more.sh` (deep
   tail; 96 extra runs at rho = 1e3 in `results/tail_more`), then
   `python3 ams_analyse.py --pool results/valid results/valid_mac32` and
   `python3 ams_analyse.py --pool results/tail results/tail_more results/cost_ams` (write `ams_summary.csv`, read by
   `make_tables.py` and `make_figures.py`). `results/xbuild` holds the check that the server and desktop builds give
   identical CSV files for the same seed.
6. Cost: `analysis/cost/run_cost.sh`, `run_cost_fold.sh` (location of the simulator's fold), `run_cost_tables.sh`
   (Jacobians and coefficients of the 35 sections at beta = 10, one core) and `run_cost_ams.sh` (192 AMS runs, which
   are also part of Table S3, in `stochastic/splitting/results/cost_ams`); raw times (wall, user and system seconds)
   in `analysis/cost/results/cost.txt`.
   Kymograph: `analysis/kymograph/run_kymo.sh` and `run_kymo_fine.sh`.

The SPDE runs of the paper used 192 trajectories per point on 192 hardware threads; one point of the main ensembles
took from about 15 s to about 3 min (Table 3 of the paper: 161-172 s for Tmax = 1500). One AMS point took 20 to 70
CPU hours (about 0.15 CPU seconds per simulated time unit).

## Reproducibility

- Every trajectory has its own random stream (xoshiro256**; trajectory j of a run with seed s starts from the state
  that splitmix64 generates from 1000003 s + 7919 j + 17), so the failure times do not depend on the number of
  threads. Apart from replicate batches, all points of one scan used the default seed 1; `seed_correlation.py`
  shows that failure times of the same trajectory index at different points are uncorrelated.
- The timing run `run_cost_fold.sh` (2026-12-17) located the beta = 10 fold of the simulator again: 14.086803, as
  stored.
- Checked on the machine that produced the results: reruns with the present `spde.cpp` of one chemical-Langevin
  point (`results/fine`), one binomial point (`results/binscan2`), one noise-free fold point (`results/detfold`) and
  two own-fold points (`results/foldgen_b11`, `results/foldgen_b10dt`) gave byte-identical CSV files; a rerun of the
  beta = 9 branch gave a byte-identical branch table (saved profiles within 3e-12), and `run_s0_beta.sh 9` reproduced
  the columns of `s0branch_b9.txt` used in the paper exactly (the second-eigenvalue columns are a diagnostic from an
  iterative eigensolver with a random start vector and change slightly). The coefficient tables used in the paper
  (`s0branch_b*.txt`, 35 sections at beta = 10) were computed on the desktop computer with a fixed, seeded start
  vector. On the server (another linear-algebra library) the same start vector returned the other of two nearly
  equal eigenvalues in the 11 rows with q >= 0.222 at beta = 10 (`analysis/cost/results/s0branch_b10_timed.txt`):
  S_eff changed by up to 3.5 % for q <= 0.3 and 9 % beyond, and the predicted rates by at most 0.3 % at the directly
  simulated points and by 1 % and 2 % at the two AMS points farthest from the fold (Section S3.4). These rows lie on
  the far side of the fold, where the eigenvalues of boundary modes come close to the slow one.
- The AMS program gives identical CSV files for the same seed on the server and on the desktop computer
  (`stochastic/splitting/results/xbuild`), and identical results before and after the last changes to its source
  (which added checks and an `incomplete` flag only).
- Other compilers, other TBB versions or other CPUs may change the last bits of floating-point results and therefore
  individual trajectories, but not the statistics.

## What is not stored

Large files that the programs regenerate: the profile folders of the continuation (step 1; only the seven beta = 10
pulses drawn in Figure 2 are stored, in `deterministic/continuation/results/beta10/prof/`), the Jacobian dumps
(step 2), binary front-position traces (`*.bin`) of the speed-fluctuation runs, and most kymograph snapshots.
Exploratory runs that the paper does not use are not included, among them the ensembles run with the biased binomial
generator of the C++ standard library before the exact sampler was added.

## Names in the code and in the paper

| paper | code | | paper | code |
|---|---|---|---|---|
| eta_C | mu | | m_P | gH |
| eta_P | lam | | K_P | dH |
| nu | rho (model parameter, `rho_par` in some scripts) | | I | S |
| rho (channel density) | rho (run argument) | | binomial channels | hscheme=1 |
| chemical-Langevin update | hscheme=0 | | mean (noise-free) update | hscheme=2 |

The SPDE output file `<out>_rep.csv` has one line per trajectory: `rep, tfail, dist, cmean` with `tfail = -1` for a
trajectory that did not fail before `Tmax`.

## License and citation

MIT license (see LICENSE). Please cite the paper; citation metadata are in CITATION.cff.
