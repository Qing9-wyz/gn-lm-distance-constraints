"""Reproduce all figures and tables for the 2D distance experiments."""
import csv
from collections import namedtuple
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from numpy.linalg import lstsq, norm
from scipy.optimize import least_squares

OUT = Path(__file__).resolve().parent / 'results'
METHODS = ('GN', 'LM')
START = (.25, .5)
Result = namedtuple('Result', 'x residual gradient trials rejected status history')


def save(name, columns, rows):
    """Write a table with a header and full-precision values."""
    with (OUT / (name + '.csv')).open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(columns.split())
        writer.writerows(rows)


def ranges(x, A):
    return norm(x - A, axis=1)


def jacobian(x, A, s):
    """Each row points from an anchor to x, scaled to unit length."""
    return (x - A) / s[:, None]


def rectangle(h):
    return np.array([[x, y] for x in (-1., 1.) for y in (-h, h)])


def solve(A, d, start, method, tol=1e-10, limit=100):
    """Full-step GN or adaptive LM. Record the retained point after each trial."""
    x = np.array(start, dtype=float)
    mu, rejected, decision = .01, 0, 'initial'
    history = []
    for k in range(limit + 1):
        s = ranges(x, A)
        r = s - d
        residual = norm(r)
        if s.min() < 1e-14:  # The range derivative is undefined at an anchor.
            g, status = np.inf, 'anchor'
            break
        J = jacobian(x, A, s)
        g = norm(J.T @ r, np.inf)
        history.append((x.copy(), decision, residual, .5 * (r @ r), g))
        if g <= tol or k == limit:
            status = 'stationary' if g <= tol else 'budget'
            break
        if method == 'GN':
            x += lstsq(J, -r, rcond=None)[0]
            decision = 'accepted'
            continue

        # Solve the damped model, then measure reduction in the original objective.
        B = np.vstack((J, np.sqrt(mu) * np.eye(2)))
        p = lstsq(B, np.r_[-r, 0., 0.], rcond=None)[0]
        step = J @ p
        pred = -step @ (r + .5 * step)
        candidate = ranges(x + p, A)
        ds = (2 * (x - A) + p) @ p / (candidate + s)  # Stable range difference.
        actual = -.5 * (ds @ (r + (candidate - d)))
        rho = actual / pred if pred > 0 else -np.inf
        decision = 'accepted' if rho > 0 else 'rejected'
        if rho > 0:
            x += p
        else:
            rejected += 1
        if rho < .25:
            mu = min(4 * mu, 1e16)
        elif rho > .75:
            mu = max(mu / 3, 1e-16)
    return Result(x, residual, g, k, rejected, status, history)


def reference(A, d, start):
    """Independent SciPy fit using a numerical Jacobian."""
    return least_squares(lambda x: ranges(x, A) - d, start, jac='3-point',
                         ftol=None, xtol=1e-14, gtol=1e-14, max_nfev=2000)


def grid_experiment():
    """Compare recovery across 40 x 40 starts and reuse selected runs for validation."""
    target = np.array([0., .5])
    grid = np.arange(-39, 40, 2) / 10
    rows, summary, maps, samples = [], [], {}, {}
    for h in (.5, .1):
        A = rectangle(h)
        d = ranges(target, A)
        for m in METHODS:
            mask = np.zeros((len(grid), len(grid)), dtype=bool)
            costs, stationary = [], 0
            for i, y in enumerate(grid):
                for j, x in enumerate(grid):
                    r = solve(A, d, (x, y), m)
                    ok = r.status == 'stationary'
                    stationary += ok
                    mask[i, j] = ok and norm(r.x - target) <= 1e-6
                    if mask[i, j]:
                        costs.append(r.trials)
                    if x == .1 and abs(y) == .1:
                        samples[h, m, y] = r
                    rows.append([h, m, x, y, *r.x, r.residual, r.gradient,
                                 r.trials, r.rejected, r.status, int(mask[i, j])])
            maps[h, m] = mask
            summary.append([h, m, len(costs), mask.size, stationary, np.median(costs),
                            mask[grid > 0].sum(), mask[grid < 0].sum()])
    save('grid', 'h method x0 y0 x y residual gradient trials rejected status hit', rows)
    save('table1', 'h method recovered total stationary median_success_trials above below', summary)
    traces = {(m, y): [t[2] for t in samples[.1, m, y].history]
              for m in METHODS for y in (.1, -.1)}
    save('histories', 'method y0 trial residual',
         ([m, y, k, v] for (m, y), tr in traces.items() for k, v in enumerate(tr)))
    basins(maps, traces)

    check_minimum(samples[.1, 'GN', -.1].x, rectangle(.1), target)
    validate(samples, target)


def check_minimum(z, A, target):
    """Evaluate the full Hessian at the reflected minimum and plot the vertical slice."""
    s, d = ranges(z, A), ranges(target, A)
    J = jacobian(z, A, s)
    H = J.T @ J
    for u, weight in zip(J, 1 - d / s):
        H += weight * (np.eye(2) - np.outer(u, u))
    save('local_minimum', 'x y residual eig_min eig_max', [[*z, norm(s - d), *np.linalg.eigvalsh(H)]])
    profile(A, d, z)


def validate(samples, target):
    """Check the solver Jacobian by centered differences and compare endpoints with SciPy."""
    checks = []
    for h, y in ((.5, -.1), (.1, -.1), (.1, .1)):
        A, x = rectangle(h), np.array([.1, y])
        fd = np.column_stack([(ranges(x + e, A) - ranges(x - e, A)) / 2e-6
                              for e in np.eye(2) * 1e-6])
        err = abs(fd - jacobian(x, A, ranges(x, A))).max()
        ref = reference(A, ranges(target, A), x)
        for m in METHODS:
            gap = norm(samples[h, m, y].x - ref.x)
            checks.append([h, *x, m, err, *ref.x, norm(ref.fun), gap])
    save('validation', 'h x0 y0 method max_jac_diff scipy_x scipy_y scipy_residual point_gap', checks)


def conditioning():
    """Vary the half-height and gradient tolerance with the target at zero."""
    rows = []
    for i in range(7):
        h = 10.**(-i)
        A = rectangle(h)
        d = ranges(np.zeros(2), A)
        kappa = np.linalg.cond(jacobian(np.zeros(2), A, d))
        error = norm(reference(A, d, START).x)
        for tol in (1e-10, 1e-14):
            for m in METHODS:
                r = solve(A, d, START, m, tol)
                rows.append([h, kappa, tol, m, norm(r.x), r.trials, r.gradient,
                             r.residual, r.status, error])
    save('conditioning', 'h kappa tol method error trials gradient residual status scipy_error', rows)
    sensitivity(rows)


def inconsistent():
    """Shorten all four unit distances by b. The optimum residual norm is 2b."""
    A = np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
    rows, paths, traces, states = [], {}, {}, []
    for b in (0., .2, .5, .8, .9, .95):
        d = np.full(4, 1 - b)
        ref = norm(reference(A, d, START).fun)
        for m in METHODS:
            r = solve(A, d, START, m)
            rows.append([b, m, r.trials, r.rejected, r.status, r.residual,
                         norm(r.x), r.gradient, 2*b, ref])
            if b != .8:
                continue
            # D1 and D2 compare each point with the previous two retained points.
            paths[m] = np.array([t[0] for t in r.history])
            traces[m] = [t[2] for t in r.history]
            for k, (x, decision, residual, objective, g) in enumerate(r.history):
                d1 = norm(x - paths[m][k-1]) if k else 0.
                d2 = norm(x - paths[m][k-2]) if k >= 2 else None
                states.append([m, k, decision, *x, norm(x), d1, d2, residual, objective, g])
    save('table2', 'b method trials rejected status residual error gradient optimum scipy_residual', rows)
    save('stress_history', 'method trial residual',
         ([m, k, v] for m, tr in traces.items() for k, v in enumerate(tr)))
    save('iterates_b08', 'method trial decision x y error step_norm two_step_norm residual objective grad_inf', states)
    stress(traces)
    iterates(paths)

    rows = []
    d = np.full(4, 1 - .8)
    for x0 in (START, (.01, .02)):
        for m in METHODS:
            r = solve(A, d, x0, m, limit=500)
            rows.append([*x0, m, r.trials, r.status, r.residual, norm(r.x)])
    save('budget_check', 'x0 y0 method trials status residual error', rows)


ink, blue, orange, gray = '#202944', '#235D9D', '#B54719', '#53627B'
styles = [('GN', blue, 'o'), ('LM', orange, 's')]
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.labelcolor': ink, 'axes.titlecolor': ink, 'text.color': ink,
                     'axes.edgecolor': gray, 'axes.titleweight': 'bold', 'pdf.fonttype': 42,
                     'axes.titlesize': 11, 'legend.fontsize': 9, 'legend.frameon': False,
                     'axes.axisbelow': True, 'grid.color': '#DFE5EA', 'grid.linewidth': .7})


def finish(fig, name):
    """Suppress varying creation timestamps so repeat runs are easy to compare."""
    fig.savefig(OUT / (name + '.pdf'), bbox_inches='tight', pad_inches=.06,
                metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)


def basins(maps, traces):
    """Show all four grid outcomes and two representative residual histories."""
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.65), layout='constrained')
    edges = np.linspace(-4, 4, 41)
    for ax, h in zip(axes, [.5, .1]):
        assert np.array_equal(maps[h, 'GN'], maps[h, 'LM'])  # One map represents both.
        ax.pcolormesh(edges, edges, maps[h,'GN'], vmin=0, vmax=1,
                      cmap=ListedColormap(['#F7D3B5', '#CBE2F4']))
        ax.set(xlabel='Starting x', ylabel='Starting y', title=f'GN and LM, h = {h}',
               xticks=[-4,-2,0,2,4], yticks=[-4,-2,0,2,4])
        ax.text(0, 2 if h == .1 else 0, 'True point', ha='center', va='center', weight='bold')
        if h == .1:
            ax.text(0, -2, 'Other minimum', ha='center', va='center', weight='bold')
    finish(fig, 'fig1_basins')
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.75), layout='constrained')
    for ax, y in zip(axes, [.1, -.1]):
        for m, color, marker in styles:
            ax.semilogy(traces[m,y], '-'+marker, label=m, color=color, ms=4,
                        mfc='white' if m == 'LM' else color, lw=1.8)
        ax.set(xlabel='Trial', ylabel='Residual norm', title=f'Start at (0.1, {y})')
        ax.grid(axis='y')
        ax.legend()
    finish(fig, 'fig2_histories')


def profile(A, d, z):
    """Plot the squared residual objective on the vertical axis of symmetry."""
    yy = np.linspace(-.8, .8, 321)
    def f(y):
        r = ranges(np.array([0.,y]), A) - d
        return .5 * (r @ r)
    vals = [f(y) for y in yy]
    np.savetxt(OUT / 'profile.csv', np.c_[yy, vals], delimiter=',', header='y,objective', comments='')
    fig, ax = plt.subplots(figsize=(7.8, 2.45), layout='constrained')
    ax.plot(yy, vals, color=ink, lw=2)
    for y, label, c in [(z[1], 'Local minimum', orange), (.5, 'Exact fit', blue)]:
        ax.scatter(y, f(y), s=48, color=c, zorder=3)
        ax.annotate(label, (y, f(y)), xytext=(0, 14), textcoords='offset points',
                    ha='center', color=c, weight='bold')
    ax.set(xlabel='Vertical coordinate y', ylabel='F(0, y)', title='Objective along x = 0 for h = 0.1',
           xlim=(-.8,.8), ylim=(-.003,.08))
    ax.grid(axis='y')
    finish(fig, 'fig3_profile')


def sensitivity(rows):
    """Use a log scale for position error and a linear scale for trial counts."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.4, 3.25), layout='constrained')
    for m, color, marker in styles:
        for t, style in [(1.e-10,'-'), (1.e-14,'--')]:
            dat = [r for r in rows if r[2] == t and r[3] == m]
            for ax, col in [(left,4), (right,5)]:
                ax.plot([r[1] for r in dat], [r[col] for r in dat], style+marker, lw=1.6,
                        ms=4, color=color, mfc=color if style=='-' else 'white',
                        label=m + r', $10^{-' + str(round(-np.log10(t))) + '}$')
    for ax in (left,right):
        ax.set(xscale='log', xlabel=r'Condition number $\kappa_2(J_*)$',
               xticks=10.**np.arange(7))
        ax.grid(axis='y')
    left.set(yscale='log', ylabel='Position error', title='Distance from the origin',
             ylim=(1.e-17, .01), yticks=10.**np.arange(-16,-1,3))
    right.set(ylabel='Trials', title='Work to reach the gradient tolerance', ylim=(2,19))
    fig.legend(*left.get_legend_handles_labels(), ncol=4, loc='outside lower center')
    finish(fig, 'fig4_conditioning')


def stress(traces):
    """A fixed vertical scale makes the nonzero optimal residual visible."""
    fig, ax = plt.subplots(figsize=(7.8, 2.8), layout='constrained')
    ax.axhline(1.6, color=gray, linestyle='--', lw=1.3, label='Minimum 1.6')
    for m, color, marker in styles:
        ax.plot(traces[m][:28], '-'+marker, color=color, ms=3.4, lw=1.8, label=m)
    ax.set(title='Inconsistent distances with b = 0.8', xlabel='Trial', ylabel='Residual norm',
           xlim=(-.3,27.3), ylim=(1.52,2.34))
    ax.grid(axis='y')
    ax.legend(loc='center right', ncol=3)
    finish(fig, 'fig5_stress')


def iterates(paths):
    """Spatial plots use the same scale. Lower plots separate coincident visits."""
    fig = plt.figure(figsize=(8.25, 5.36))
    for j, (method, color, title) in enumerate([
        ('GN', blue, 'Gauss–Newton'), ('LM', orange, 'Levenberg–Marquardt')]):
        x = paths[method]
        k = np.arange(len(x))
        left = 0.09 + 0.505*j
        ax = fig.add_axes([left, .363, .382, .588])
        ax.set_aspect('equal', adjustable='box')
        ticks = [-.6, -.3, 0, .3, .6]
        ax.set(xlim=(-.755,.755), ylim=(-.755,.755), xticks=ticks, yticks=ticks,
               xlabel='Horizontal position', ylabel='Vertical position')
        ax.set_title(title, fontsize=13, pad=8, color=color)
        ax.grid()
        ax.axhline(0, color='#a1afbc', lw=.85)
        ax.axvline(0, color='#a1afbc', lw=.85)
        ax.scatter(*x.T, color=color, edgecolor='white', linewidths=.55, s=44, zorder=3)
        ax.scatter(*x[0], marker='D', s=58, facecolor='white', edgecolor=ink,
                   linewidth=1.6, zorder=5)
        ax.scatter(0, 0, marker='*', s=145, facecolor='#FFD16C', edgecolor=ink,
                   linewidth=.95, zorder=4)
        def label(i, text, where, align='left', c=color):
            ax.annotate(text, x[i], xytext=where, fontsize=10.2, weight='bold',
                        ha=align, va='center', color=c, zorder=6,
                        arrowprops=dict(arrowstyle='-', color=c, lw=.85, shrinkB=5))
        if method == 'GN':
            label(0, 'Start', (-.18,.55), 'right', ink)
            label(1, '1', (-.65,-.26))
            label(2, '2', (.63,.29))
            label(-2, 'Late odd trials', (-.22,-.64))
            label(-1, 'Late even trials', (.30,.685), 'right')
        else:
            label(0, 'Start (k = 0, 1)', (-.10,.55), 'right', ink)
            label(2, '2', (-.58,-.53))
            label(3, '3', (.62,.49))
            label(4, '4', (-.5,-.14))
            label(5, '5', (.39,.18))
            label(-1, 'Trial 27', (.21,-.17), 'left', ink)
        strip = fig.add_axes([left, .091, .382, .141])
        strip.set(xlabel='Trial number $k$', ylabel='Horizontal\nposition',
                  xticks=[0,20,40,60,80,100] if j==0 else [0,5,10,15,20,27],
                  yticks=[-.6,0,.6], ylim=(-.78,.78), xlim=(-.02*k[-1],1.02*k[-1]))
        strip.grid(axis='y')
        strip.axhline(0, color='#a1afbc', lw=.85)
        strip.scatter(k, x[:,0], s=11 if j==0 else 18, c=color, linewidths=0, zorder=3)
        strip.scatter(0, x[0,0], s=23, marker='D', facecolor='white', edgecolor=ink,
                      linewidth=1.1, zorder=4)
    finish(fig, 'fig6_iterates')


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    grid_experiment()
    conditioning()
    inconsistent()
