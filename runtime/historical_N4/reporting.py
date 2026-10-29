"""Final output only; fit each fixed window once and draw from its saved fit."""
import json
import math
import numpy as np
from scipy.stats import linregress
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def write_summary(out, record):
    nonfinite = {}

    def clean(value, path=''):
        if isinstance(value, float) and not math.isfinite(value):
            nonfinite[path] = repr(value)
            return None
        if isinstance(value, dict):
            return {key: clean(item, path + '.' + key) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(item, f'{path}[{i}]') for i, item in enumerate(value)]
        return value

    output = clean(record)
    output['nonfinite_values_repr'] = nonfinite
    (out / 'summary.json').write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')


def fit_windows(case, times, norms):
    windows = [('half_window', len(times) // 2), ('full_window', 0)]
    windows.append(('doswell_twenty_percent_window', (len(times)-1)//5)
                   if case.startswith('D') else ('original_plot_index40', 40))
    fits = {}
    for name, first in windows:
        x, y = times[first:], norms[first:]
        row = {'window': [float(x[0]), float(x[-1])], 'first_index': first,
               'samples': len(x), 'saved_norm_dtype': str(y.dtype),
               'method': 'scipy.stats.linregress(time, log(norm))',
               'status': 'UNDEFINED', 'decay_rate': None, 'r_squared': None,
               'slope': None, 'intercept': None}
        if not (np.isfinite(x).all() and np.isfinite(y).all() and (y > 0).all()):
            row['reason'] = 'NONFINITE_OR_NONPOSITIVE_SAMPLES_RETAINED'
        else:
            fit = linregress(x, np.log(y))
            scalars = dict(slope=float(fit.slope), intercept=float(fit.intercept),
                           r_squared=float(fit.rvalue ** 2), decay_rate=-float(fit.slope))
            if all(math.isfinite(value) for value in scalars.values()):
                row.update(scalars, status='DEFINED')
            else:
                row['reason'] = 'NONFINITE_REGRESSION_OUTPUT'
                row['regression_scalar_repr'] = {key: repr(value) for key, value in scalars.items()}
        fits[name] = row
    return fits


def plot_saved_fits(out, times, norms, fits):
    for name, fit in fits.items():
        plt.rcParams.update({'font.size': 16})
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(times, norms, color='b', linewidth=2,
                label=r'$\Vert\theta_h\Vert_{\dot{H}^{-1}(\Omega)}$')
        if fit['status'] == 'DEFINED':
            ax.plot(times, np.exp(fit['intercept'] + fit['slope'] * times),
                    'r--', linewidth=2, label=f"fit: rate={fit['decay_rate']:.6g}")
        else:
            ax.text(0.02, 0.03, fit['reason'], transform=ax.transAxes, fontsize=9)
        ax.set_xlabel(r'$t$')
        ax.set_ylabel(r'$\Vert\theta_h\Vert_{\dot{H}^{-1}(\Omega)}$')
        ax.set_yscale('log')
        ax.margins(x=0)
        ax.legend()
        stem = 'mixnorm_' + name
        fig.savefig(out / (stem + '.png'), bbox_inches='tight')
        fig.savefig(out / (stem + '.eps'), bbox_inches='tight', format='eps')
        plt.close(fig)
