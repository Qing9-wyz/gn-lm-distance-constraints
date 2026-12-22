"""Regenerate all numerical summaries and vector figures from synthetic data."""
import csv
from pathlib import Path
import numpy as np
from numpy.linalg import norm
from scipy.optimize import least_squares
from solvers import ranges, jacobian, solve
import figures

OUT = Path(__file__).resolve().parent / 'results'
METHODS = ('GN', 'LM')
START = [.25, .5]
AXES = np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])


def rectangle(h):
    """The four corners of a rectangle with half-height h and half-width one."""
    return np.array([[x, y] for x in (-1., 1.) for y in (-h, h)])


def save(name, columns, rows):
    """Write full-precision results, retaining the column order used in the paper."""
    with (OUT / (name + '.csv')).open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(columns.split())
        writer.writerows(rows)


def check(A, d, x):
    """Compare the analytic Jacobian to a centered finite difference."""
    D = np.eye(2) * 1.e-6
    fd = np.column_stack([(ranges(x + e, A) - ranges(x - e, A)) / 2.e-6 for e in D])
    err = abs(fd - jacobian(x, A)).max()
    assert err < 1.e-8
    return err


def reference(A, d, start):
    """Independent local reference with a numerical Jacobian and tight tolerances."""
    return least_squares(lambda x: ranges(x, A) - d, start, jac='3-point',
                         method='trf', ftol=None, xtol=1.e-14, gtol=1.e-14,
                         max_nfev=2000)


def grid_experiment():
    """Separate recovery of the known point from reaching any stationary point."""
    target = np.array([0., .5])
    grid = np.arange(-39, 40, 2) / 10.
    rows, summary, maps, traces = [], [], {}, {}
    for h in [.5, .1]:
        A = rectangle(h)
        d = ranges(target, A)
        for m in METHODS:
            mask = np.zeros((len(grid), len(grid)))
            costs, stationary, other = [], 0, []
            for i, y in enumerate(grid):
                for j, x in enumerate(grid):
                    r = solve(A, d, [x, y], m)
                    ok = r.status == 'stationary'
                    hit = ok and norm(r.x - target) <= 1.e-6
                    stationary += int(ok)
                    if hit:
                        costs.append(r.trials)
                    elif ok:
                        other.append(r.x)
                    mask[i, j] = 1 if hit else (0 if ok else -1)
                    rows.append([h, m, x, y, *r.x, r.residual, r.gradient,
                                 r.trials, r.rejected, r.status, int(hit)])
            maps[h, m] = mask
            summary.append([h, m, len(costs), mask.size, stationary, np.median(costs),
                            *[int((mask[idx] == 1).sum()) for idx in (grid > 0, grid < 0)]])
            if other:
                print(f"{m} at h={h:g}: {len(other)} runs reached a different stationary point.")
            if h == .1:
                for y in [.1, -.1]:
                    traces[m, y] = solve(A, d, [.1, y], m).history
    save('grid', 'h method x0 y0 x y residual gradient trials rejected status hit', rows)
    save('table1', 'h method recovered total stationary median_success_trials above below', summary)
    save('histories', 'method y0 trial residual',
         [[m, y, i, v] for (m, y), tr in traces.items() for i, v in enumerate(tr)])
    # Verify that the reflected endpoint is a strict local minimum via its Hessian.
    z = solve(A, d, [.1, -.1], 'GN').x
    J = jacobian(z, A)
    H = J.T @ J
    for u, dist, prescribed in zip(J, ranges(z, A), d):
        H += (1 - prescribed / dist) * (np.eye(2) - np.outer(u, u))
    vals = np.linalg.eigvalsh(H)
    assert vals[0] > 0
    save('local_minimum', 'x y residual eig_min eig_max', [[*z, norm(ranges(z,A)-d), *vals]])
    for height, method, hits, total, _, median, *_ in summary:
        print(f"{method}, h={height:g}: recovered {hits}/{total}, median {median:g} trials")
    print(f"Second minimum at y = {z[1]:.6f}, Hessian eigenvalues {vals}")
    figures.basins(OUT, maps, traces)
    figures.profile(OUT, A, d, z)


def conditioning():
    """Move the rows of anchors together, keeping x* fixed at the origin."""
    rows = []
    for i in range(7):
        h = 10.**(-i)
        A = rectangle(h)
        d = ranges(np.zeros(2), A)
        kappa = np.linalg.cond(jacobian(np.zeros(2), A))
        assert np.isclose(kappa, 1/h)
        ref = reference(A, d, START)
        for tol in (1.e-10, 1.e-14):
            for m in METHODS:
                r = solve(A, d, START, m, tol=tol)
                rows.append([h, kappa, tol, m, norm(r.x), r.trials, r.gradient,
                             r.residual, r.status, norm(ref.x)])
    save('conditioning', 'h kappa tol method error trials gradient residual status scipy_error', rows)
    figures.sensitivity(OUT, rows)


def inconsistent():
    """Shorten all four radial targets equally. The origin remains optimal."""
    rows, traces, paths = [], {}, {}
    for b in (0., .2, .5, .8, .9, .95):
        d = np.full(4, 1. - b)
        ref = reference(AXES, d, START)
        assert abs(norm(ref.fun) - 2*b) < 1.e-7
        for m in METHODS:
            r = solve(AXES, d, START, m)
            rows.append([b, m, r.trials, r.rejected, r.status, r.residual,
                         norm(r.x), r.gradient, 2*b, norm(ref.fun)])
            if b == .8:
                traces[m] = r.history
                paths[m] = r
    save('table2', 'b method trials rejected status residual error gradient optimum scipy_residual', rows)
    save('stress_history', 'method trial residual',
         [[m, i, v] for m, tr in traces.items() for i, v in enumerate(tr)])
    figures.stress(OUT, traces)
    report_positions(paths, AXES, np.full(4, 1.-.8))
    # A nearby start distinguishes local attraction from failure farther away.
    rows = []
    for x0 in (START, [.01, .02]):
        for m in METHODS:
            r = solve(AXES, np.full(4, 1.-.8), x0, m, limit=500)
            if x0 == START and m == 'GN':
                trail = np.asarray(r.positions[-3:])
                assert norm(trail[2]-trail[1]) > 1.7
                assert norm(trail[2]-trail[0]) < 1.e-9
            rows.append([*x0, m, r.trials, r.status, r.residual, norm(r.x)])
    save('budget_check', 'x0 y0 method trials status residual error', rows)


def report_positions(paths, anchors, d):
    """Save all retained states for Figure 6, including the start and rejections."""
    rows = []
    for method, result in paths.items():
        x = np.asarray(result.positions)
        assert len(x) == len(result.decisions) == len(result.history) == result.trials + 1
        assert result.decisions.count('rejected') == result.rejected
        for k, point in enumerate(x):
            if result.decisions[k] == 'rejected':
                assert np.array_equal(point, x[k-1])
            distances = ranges(point, anchors)
            r = distances - d
            assert np.isclose(norm(r), result.history[k], atol=1.e-14, rtol=1.e-14)
            step = norm(point - x[k-1]) if k else 0.
            two_step = norm(point - x[k-2]) if k >= 2 else None
            grad = norm(jacobian(point, anchors).T @ r, np.inf)
            rows.append([method, k, result.decisions[k], *point, norm(point),
                         step, two_step, norm(r), 0.5 * (r @ r), grad])
        assert np.array_equal(x[-1], result.x)
    gn = np.array(paths['GN'].positions)
    # Test a two-cycle using both parity groups, not just the residual norm.
    assert np.max(norm(gn[-20:] - gn[-22:-2], axis=1)) < 1.e-9
    assert np.min(norm(np.diff(gn[-20:], axis=0), axis=1)) > 1.7
    assert norm(paths['LM'].x) < 1.e-9
    save('iterates_b08', 'method trial decision x y error step_norm two_step_norm residual objective grad_inf', rows)
    for method, result in paths.items():
        print(f"{method}, b=0.8: {result.trials} trials, residual norm "
              f"{result.residual:.6f}, status {result.status}")
    figures.iterates(OUT, paths)


def main():
    """No random inputs or downloaded data are needed."""
    OUT.mkdir(exist_ok=True)
    validation = []
    for A, target, x in [(rectangle(.5), [0., .5], [.1, -.1]),
                         (rectangle(.1), [0., .5], [.1, -.1]),
                         (rectangle(.1), [0., .5], [.1, .1])]:
        d = ranges(target, A)
        err = check(A, d, x)
        ref = reference(A, d, x)
        for m in METHODS:
            r = solve(A, d, x, m)
            gap = norm(r.x - ref.x)
            assert gap < 1.e-6
            validation.append([A[-1, 1], *x, m, err, *ref.x, norm(ref.fun), gap])
    save('validation', 'h x0 y0 method max_jac_diff scipy_x scipy_y scipy_residual point_gap', validation)
    grid_experiment()
    conditioning()
    inconsistent()
    print('Tables and vector figures are in', OUT)


if __name__ == '__main__':
    main()
