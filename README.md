# Gauss–Newton and Levenberg–Marquardt for 2D distance constraints

Ziyu Zhu · New York University · MATH-GA 2043 Scientific Computing

This code reproduces all six figures and both tables in *Convergence and
Robustness of Gauss–Newton and Levenberg–Marquardt for 2D Distance Constraints*.
Both solvers estimate a point in the plane from its distances to four anchors.
The experiments vary the starting point, the anchor geometry and the consistency
of the prescribed distances.

## Run the experiments

The reference system was Debian GNU/Linux 13 (x86-64) with CPython 3.12.16,
NumPy 2.3.5, SciPy 1.17.0 and Matplotlib 3.10.8. These three Python packages are
pinned in [requirements.txt](requirements.txt). Use Python 3.12.

On macOS or Linux, run the following commands in a terminal.

```sh
git clone https://github.com/Qing9-wyz/gn-lm-distance-constraints.git
cd gn-lm-distance-constraints
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python RUNME.py
```

On Windows, run the following commands in PowerShell.

```powershell
git clone https://github.com/Qing9-wyz/gn-lm-distance-constraints.git
cd gn-lm-distance-constraints
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe RUNME.py
```

If you downloaded a ZIP, extract it and open the directory containing
`RUNME.py` before running the commands starting with virtual environment creation.

[RUNME.py](RUNME.py) generates all inputs analytically. There are no random
samples, external data files, network requests during the experiments, display
requirements or LaTeX dependencies. A run takes about 10 seconds on the reference
system. Each run creates or replaces 6 vector PDFs and 11 CSV files in
`results/`. The directory is intentionally excluded from version control.

## Match the output to the report

| Section | Output | What to inspect |
| --- | --- | --- |
| 2.4 | `validation.csv` | Centered differences and independent SciPy solutions |
| 3.1–3.2 | `table1.csv`, `grid.csv`, `fig1_basins.pdf` | Recovery and trial counts for 1,600 starts per geometry and solver |
| 3.2 | `histories.csv`, `fig2_histories.pdf` | Residual histories from two starting heights |
| 3.3 | `profile.csv`, `local_minimum.csv`, `fig3_profile.pdf` | Objective slice and Hessian eigenvalues at the second minimum |
| 4 | `conditioning.csv`, `fig4_conditioning.pdf` | Position errors and trial counts for seven condition numbers and two tolerances |
| 5.1–5.2 | `table2.csv`, `stress_history.csv`, `fig5_stress.pdf` | Six bias levels and the first 27 trials at b = 0.8 |
| 5.3–5.4 | `budget_check.csv`, `iterates_b08.csv`, `fig6_iterates.pdf` | Effect of initialization and the two-cycle in the GN positions |

## Numerical checks

[solvers.py](solvers.py) implements the distance residuals, analytic Jacobian,
full-step GN and adaptive LM. Both use direct least-squares solves. The default
stopping threshold is 1e-10 for the infinity norm of the gradient. Each proposed
step counts toward the 100-trial budget, including a rejected LM step.
[figures.py](figures.py) draws the plots from the computed values.

- **Starting points.** Both methods recover the target from 1,600 starts when
  h = 0.5 and 800 starts when h = 0.1. All 6,400 runs pass the gradient test.
- **Conditioning.** At a condition number of one million, the default GN and LM
  position errors are approximately 2.50e-4 and 2.05e-4.
- **Incompatible distances.** With b = 0.8 and start (0.25, 0.5), LM reaches
  the minimum residual norm 1.6 in 27 trials. GN alternates between two points
  with residual norm about 2.262. A separate run checks the oscillation at 500
  trials. Starting at (0.01, 0.02) gives GN convergence in 92 trials.

Figure 6 plots retained positions. Trial 0 is the start, and a rejection repeats
the previous point. In `iterates_b08.csv`, `step_norm` and `two_step_norm`
correspond to the distances D1 and D2 in Section 5.4. The first step length
is set to zero at trial 0, and D2 is blank until trial 2. At GN trial 100,
D1 is about 1.704 and D2 is below 1e-12 on the reference system.

Small floating-point differences across platforms may change the last digits
or the trial at which a tolerance is reached.

## Method reference

J. Nocedal and S. J. Wright, *Numerical Optimization*, 2nd ed., Springer, 2006,
Chapter 10, especially Section 10.3.
