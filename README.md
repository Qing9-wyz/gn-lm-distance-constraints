# Gauss–Newton and Levenberg–Marquardt for 2D distance constraints

Ziyu Zhu · NYU · MATH-GA 2043

`RUNME.py` compares two least-squares solvers using four fixed anchors.
It generates all distances and starting points deterministically.

## Reproduce the report

Tested on Debian 13 (x86-64) with Python 3.12.16, NumPy 2.3.5,
SciPy 1.17.0 and Matplotlib 3.10.8. With Python 3.12, run the following
from the repository root after cloning or unzipping.

```sh
python -m pip install -r requirements.txt
python RUNME.py
```

The run takes about 10 seconds and writes six vector PDFs and eleven CSVs
to `results/`. No external data or display is required.

| Report | Experiment | Main outputs |
| --- | --- | --- |
| Section 2.4 | Jacobian and SciPy checks | `validation.csv` |
| Section 3 | Starting points and local minima | Figures 1–3, `table1.csv` |
| Section 4 | Conditioning and position error | Figure 4, `conditioning.csv` |
| Section 5 | Inconsistent distances | Figures 5–6, `table2.csv`, `iterates_b08.csv` |

At bias 0.8 from (0.25, 0.5), LM reaches a residual norm of 1.6 in 27 trials.
GN oscillates with a residual norm near 2.262. Rejected steps count as trials.
