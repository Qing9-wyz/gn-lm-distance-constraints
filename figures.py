"""Vector plots for the report. Data come from RUNME.py."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from solvers import ranges

ink, blue, orange, gray = '#202944', '#235D9D', '#B54719', '#53627B'
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.labelcolor': ink, 'axes.titlecolor': ink, 'text.color': ink,
                     'axes.edgecolor': gray, 'axes.titleweight': 'bold', 'pdf.fonttype': 42,
                     'axes.titlesize': 11, 'legend.fontsize': 9, 'legend.frameon': False,
                     'axes.axisbelow': True, 'grid.color': '#DFE5EA', 'grid.linewidth': .7})


def finish(fig, out, name):
    """Suppress varying creation timestamps so repeat runs are easy to compare."""
    fig.savefig(out / (name + '.pdf'), bbox_inches='tight', pad_inches=.06,
                metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)


def basins(out, maps, traces):
    """Show all four grid outcomes and two representative residual histories."""
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.65), layout='constrained')
    for ax, h in zip(axes, [.5, .1]):
        assert np.array_equal(maps[h,'GN'], maps[h,'LM'])
        assert np.all(maps[h,'GN'] >= 0)
        edges = np.linspace(-4, 4, 41)
        ax.pcolormesh(edges, edges, maps[h,'GN'], vmin=0, vmax=1,
                      cmap=ListedColormap(['#F7D3B5', '#CBE2F4']))
        ax.set(xlabel='Starting x', ylabel='Starting y', title=f'GN and LM, h = {h}',
               xticks=[-4,-2,0,2,4], yticks=[-4,-2,0,2,4])
        ax.text(0, 2 if h == .1 else 0, 'True point', ha='center', va='center', weight='bold')
        if h == .1:
            ax.text(0, -2, 'Other minimum', ha='center', va='center', weight='bold')
    finish(fig, out, 'fig1_basins')
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.75), layout='constrained')
    for ax, y in zip(axes, [.1, -.1]):
        for m, color, marker in [('GN',blue,'o'),('LM',orange,'s')]:
            ax.semilogy(traces[m,y], '-'+marker, label=m, color=color, ms=4,
                        mfc='white' if m == 'LM' else color, lw=1.8)
        ax.set(xlabel='Trial', ylabel='Residual norm', title=f'Start at (0.1, {y})')
        ax.grid(axis='y')
        ax.legend()
    finish(fig, out, 'fig2_histories')


def profile(out, A, d, z):
    """Plot the squared residual objective on the vertical axis of symmetry."""
    yy = np.linspace(-.8, .8, 321)
    def f(y):
        r = ranges(np.array([0.,y]), A) - d
        return .5 * (r @ r)
    vals = [f(y) for y in yy]
    np.savetxt(out / 'profile.csv', np.c_[yy, vals], delimiter=',', header='y,objective', comments='')
    fig, ax = plt.subplots(figsize=(7.8, 2.45), layout='constrained')
    ax.plot(yy, vals, color=ink, lw=2)
    for y, label, c in [(z[1], 'Local minimum', orange), (.5, 'Exact fit', blue)]:
        ax.scatter(y, f(y), s=48, color=c, zorder=3)
        ax.annotate(label, (y, f(y)), xytext=(0, 14), textcoords='offset points',
                    ha='center', color=c, weight='bold')
    ax.set(xlabel='Vertical coordinate y', ylabel='F(0, y)', title='Objective along x = 0 for h = 0.1',
           xlim=(-.8,.8), ylim=(-.003,.08))
    ax.grid(axis='y')
    finish(fig, out, 'fig3_profile')


def sensitivity(out, rows):
    """Use a log scale for position error and a linear scale for trial counts."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.4, 3.25), layout='constrained')
    for m, color, marker in [('GN', blue, 'o'), ('LM', orange, 's')]:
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
    finish(fig, out, 'fig4_conditioning')


def stress(out, traces):
    """A fixed vertical scale makes the nonzero optimal residual visible."""
    fig, ax = plt.subplots(figsize=(7.8, 2.8), layout='constrained')
    ax.axhline(1.6, color=gray, linestyle='--', lw=1.3, label='Minimum 1.6')
    for m, color, marker in [('GN', blue, 'o'), ('LM', orange, 's')]:
        ax.plot(traces[m][:28], '-'+marker, color=color, ms=3.4, lw=1.8, label=m)
    ax.set(title='Inconsistent distances with b = 0.8', xlabel='Trial', ylabel='Residual norm',
           xlim=(-.3,27.3), ylim=(1.52,2.34))
    ax.grid(axis='y')
    ax.legend(loc='center right', ncol=3)
    finish(fig, out, 'fig5_stress')


def iterates(out, paths):
    """Spatial plots use the same scale. Lower plots separate coincident visits."""
    fig = plt.figure(figsize=(8.25, 5.36))
    for j, (method, color, title) in enumerate([
        ('GN', blue, 'Gauss–Newton'), ('LM', orange, 'Levenberg–Marquardt')]):
        x = np.asarray(paths[method].positions)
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
        # No jitter. Leaders link labels to observed points, not to other trials.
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
    finish(fig, out, 'fig6_iterates')
