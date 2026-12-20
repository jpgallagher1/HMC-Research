# Dec 7, 2026
# Sliced W1 error plots for the banana, in the style of the p-chi plotting.py. Plots only: the
# values are read from OUTPUT/sw_data/, written by sliced_wasserstein.py from the blocks of
# timed_blocks.py (sliced W_1 against 10_000 exact banana samples, over all retained states).
# One plot per (tau, T); --tau / --T pick some (default: every tau and T in metadata.json).
# --xaxis and --scale select the axes; --ppt True gives 16 pt text for slides.

from pathlib import Path
import argparse
import json
import warnings

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# =============================================================================
# Configuration
# =============================================================================

parser = argparse.ArgumentParser()
parser.add_argument('--output', type=Path, default=Path('/scratch/johngallagher/banana_blocks'))
parser.add_argument('--tau', type=float, nargs='+', default=None)   # default: all taus
parser.add_argument('--T', type=float, nargs='+', default=None)     # default: all Ts
parser.add_argument('--xaxis', choices=['time', 'iter'], default='time')
parser.add_argument('--scale', choices=['loglog', 'semilog'], default='loglog')
parser.add_argument('--ppt', type=lambda x: x.lower() in ('true', '1', 'yes'), default=False)   # True: 16 pt text
args = parser.parse_args()
base = args.output
sw_base = base / 'sw_data'
plotpath = base / ('plot_ppt' if args.ppt else 'plot')
plotpath.mkdir(exist_ok=True)

with open(base / 'metadata.json') as f:
    metadata = json.load(f)
with open(sw_base / 'settings.json') as f:
    sw_settings = json.load(f)

methods = metadata['methods']
taus = metadata['taus']
Ts = metadata['Ts']
tol = metadata['tol']
max_iter = metadata['max_iter']
AA_m = metadata['AA_m']
n_pts = metadata['n_pts']
plot_taus = args.tau or taus
plot_Ts = args.T or Ts
assert all(tau in taus for tau in plot_taus) and all(T in Ts for T in plot_Ts), \
    f'tau={plot_taus}, T={plot_Ts} not all in {base}: taus {taus}, Ts {Ts}'
plot_order = [meth for meth in ['AA', 'LF', 'FPI', 'Newton'] if meth in methods]
legend_order = [meth for meth in ['LF', 'FPI', 'AA', 'Newton'] if meth in methods]
colors = {'AA': 'C0', 'LF': 'C1', 'FPI': 'C2', 'Newton': 'C3', 'Newt': 'C3'}
markers = {'LF': '-o', 'AA': '-*', 'Newt': '-^', 'Newton': '-^', 'FPI': '-v'}
labels = {'LF': 'HMC-LF', 'AA': 'CHMC-AA', 'Newt': r'CHMC-Newton', 'Newton': r'CHMC-Newton', 'FPI': 'CHMC-FPI'}

# =============================================================================
# Load the sliced W1 values
# =============================================================================

files = sorted(sw_base.glob('*/tau_*/T_*/run_*.npz'))
if not files:
    raise ValueError(f'No sliced W1 results in {sw_base}; run sliced_wasserstein.py first.')
n_runs = max(int(path.stem.split('_')[1]) for path in files) + 1
with np.load(files[0]) as result:
    lens = result['lens']

# Axis order as in the p-chi plots: tau, T, length, run.
shape = (len(taus), len(Ts), len(lens), n_runs)
sw_metrics = {meth: np.full(shape, np.nan) for meth in methods}
runtimes = {meth: np.full(shape, np.nan) for meth in methods}

for meth in methods:
    for j in range(len(taus)):
        for k in range(len(Ts)):
            for i in range(n_runs):
                path = sw_base / meth / f'tau_{taus[j]}' / f'T_{Ts[k]}' / f'run_{i}.npz'
                if not path.exists():
                    continue
                with np.load(path) as result:
                    if not np.array_equal(result['lens'], lens):
                        raise ValueError(f'{path} has different chain lengths; rerun sliced_wasserstein.py')
                    sw_metrics[meth][j, k, :, i] = result['sw']
                    runtimes[meth][j, k, :, i] = result['runtime']

# =============================================================================
# Plot individual runs and means
# =============================================================================

fs = {'fontsize': 16} if args.ppt else {}     # title, axis labels and legend size for slides
xaxis, scale = args.xaxis, args.scale
plot = plt.loglog if scale == 'loglog' else plt.semilogy
saved = []

for tau in plot_taus:
    j = taus.index(tau)
    for T in plot_Ts:
        k = Ts.index(T)
        if not any(np.isfinite(sw_metrics[meth][j, k]).any() for meth in methods):
            print(f'No sliced W1 data for tau={tau}, T={T}; skipped')
            continue
        fig = plt.figure(figsize=(8, 6))
        handles = {}
        for meth in plot_order:
            errors = sw_metrics[meth][j, k]
            if not np.isfinite(errors).any():
                continue
            times = runtimes[meth][j, k]
            times = np.where(times > 0, times, np.nan)  # log x: non-positive runtimes are invalid
            x = np.broadcast_to(lens[:, None], errors.shape).astype(float) if xaxis == 'iter' else times
            for i in range(errors.shape[-1]):           # each run, NaNs dropped so the line connects
                ok = np.isfinite(errors[:, i]) & np.isfinite(x[:, i])
                plot(x[ok, i], errors[ok, i], markers[meth], color=colors[meth], alpha=0.15)

            # nanmean over the runs that have data at each length (runs paired: error and x both finite).
            # Extended runs end at different lengths, so the tail is a mean over fewer runs.
            valid = np.isfinite(errors) & np.isfinite(x)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)    # lengths with no runs give NaN
                avg_error = np.nanmean(np.where(valid, errors, np.nan), axis=-1)
                avg_x = np.nanmean(np.where(valid, x, np.nan), axis=-1)
            ok = np.isfinite(avg_error) & np.isfinite(avg_x)
            handles[meth], = plot(avg_x[ok], avg_error[ok], markers[meth], color=colors[meth],
                                  label=f'Mean {labels[meth]}', alpha=1)

        title = r'Sliced Wasserstein $W_1$ Error, banana ($d = 2$)'
        subtitle = '\n' + rf'$\tau = {tau}$, $T = {T}$, {sw_settings["n_projections"]} projections'
        subtitle += '\n' + rf'AA window ${AA_m}$, tol $= {tol:g}$, max iter $= {max_iter}$, AVF nodes $= {n_pts}$'
        plt.title(title + subtitle, **fs)
        plt.xlabel('MCMC Iterations' if xaxis == 'iter' else 'Time (s)', **fs)
        plt.ylabel(r'Sliced Wasserstein $W_1$ Error', **fs)
        plt.grid(which='minor', alpha=0.3)
        plt.grid(which='major', alpha=0.3)
        order = [meth for meth in legend_order if meth in handles]
        plt.legend([handles[meth] for meth in order], [f'Mean {labels[meth]}' for meth in order], **fs)
        if args.ppt:
            plt.tick_params(labelsize=14)      # axis tick numbers
        plt.tight_layout()
        folder = plotpath / 'sw' / f'tau_{tau}'.replace('.', '_') / f'T_{T}'.replace('.', '_')
        folder.mkdir(parents=True, exist_ok=True)
        out = folder / f'banana_sw_{xaxis}_{scale}.png'
        plt.savefig(out, dpi=200)
        plt.close(fig)
        saved.append(out)

print(f'{len(saved)} plots saved under {plotpath / "sw"}')
