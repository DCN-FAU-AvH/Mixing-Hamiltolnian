"""Render exactly five paper panels from already completed, pinned full curves.

No solver, optimizer, norm evaluation, fit, or production module is invoked.
The existing full-window fit coefficients are copied from returned summaries.
The four-case drawing/crop methods and N4 crop function are loaded verbatim
from SHA-pinned historical plotting sources, without executing their drivers.
"""
from pathlib import Path
import ast
import hashlib
import json
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.transforms import Bbox
from matplotlib.ticker import FixedLocator, LogFormatterSciNotation
import numpy as np
from PIL import Image

AUDIT = Path(__file__).resolve().parent
PROJECT = AUDIT.parent
PAPER = PROJECT / 'figures/frozen'
OUT = PROJECT / 'results/paper_mixnorms'
PREFIX = dict(C1='cellular_constant', C2='cellular_oscillatory',
              D1='doswell_constant', D2='doswell_oscillatory')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def raw_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                               allow_nan=False) + '\n')


def image_inventory():
    return {str(p.relative_to(PAPER)): sha(p)
            for p in sorted((PAPER / 'images').rglob('*')) if p.is_file()}


def load_style(bindings):
    """Execute only the three historical plotting methods and N4 crop helper."""
    path = PROJECT / bindings['style']['four_case_source']['path']
    tree = ast.parse(path.read_text())
    original = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                    and n.name == 'Renderer')
    chosen = [n for n in original.body if isinstance(n, ast.FunctionDef)
              and n.name in ('configure', 'curve', 'save')]
    require(len(chosen) == 3, 'Missing original four-case rendering methods')
    cls = ast.ClassDef(name='Renderer', bases=[], keywords=[], body=chosen,
                       decorator_list=[])
    module = ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[]))
    scope = dict(plt=plt, np=np, Image=Image, Bbox=Bbox, sha=sha,
                 require=require, PREFIX=PREFIX)
    exec(compile(module, str(path), 'exec'), scope)
    renderer = scope['Renderer']()
    renderer.out = OUT
    renderer.style = json.loads((PROJECT / bindings['style']['four_case_style']['path']).read_text())
    # Same curve-relevant defaults; older local Matplotlib lacks the raster-only
    # interpolation_stage setting. These five panels contain no raster artists.
    plt.rcdefaults()
    plt.rcParams['agg.path.chunksize'] = 10000
    if 'image.interpolation_stage' in plt.rcParams:
        plt.rcParams['image.interpolation_stage'] = 'data'

    n4_path = PROJECT / bindings['style']['n4_source']['path']
    tree = ast.parse(n4_path.read_text())
    canvas = next(n for n in tree.body if isinstance(n, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == 'CANVAS' for t in n.targets))
    save = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_save')
    module = ast.fix_missing_locations(ast.Module(body=[canvas, save], type_ignores=[]))
    scope4 = dict(plt=plt, Image=Image, Bbox=Bbox, _sha=sha)
    exec(compile(module, str(n4_path), 'exec'), scope4)
    return renderer, scope4['_save']


def plot_record(fig, t, norm):
    ax = fig.axes[0]
    require(len(ax.lines) == 2, 'Expected data and full-window fit only')
    for line in ax.lines:
        require(np.array_equal(line.get_xdata(), t), 'Plot omits or changes time samples')
    require(np.array_equal(ax.lines[0].get_ydata(), norm), 'Plot changes data samples')
    return dict(all_samples_plotted=True, samples=len(t),
                time_array_sha256=raw_sha(t), norm_array_sha256=raw_sha(norm),
                fit_line_array_sha256=raw_sha(ax.lines[1].get_ydata()),
                x_label=ax.get_xlabel(), y_label=ax.get_ylabel(),
                y_scale=ax.get_yscale(), font_size=plt.rcParams['font.size'],
                figure_inches=fig.get_size_inches().tolist(),
                legend=[x.get_text() for x in ax.get_legend().get_texts()],
                colors=[x.get_color() for x in ax.lines],
                linewidths=[x.get_linewidth() for x in ax.lines])


def preserve_visible_tick_style(fig, case):
    """Keep the minor-log labels visible in the five backed-up originals.

    Matplotlib 3.8 suppresses these labels for C1/D1 under its default span
    threshold; the original four-case PNGs display 2, 3, 4 and 6 multiples.
    This only formats the axis, without touching the curves or fit.
    """
    ax = fig.axes[0]
    ax.yaxis.set_minor_formatter(LogFormatterSciNotation(
        base=10, minor_thresholds=(1.5, .4)))
    if case == 'C2':
        ax.xaxis.set_major_locator(FixedLocator([.2, .4, .6, .8, 1.]))


def main():
    binding_path = AUDIT / 'mixnorm_render_bindings.json'
    b = json.loads(binding_path.read_text())
    pinned = [*b['style'].values(), *b['evidence']]
    for case in b['cases']:
        pinned += [case['curve'], case['summary']]
        if 'before' in case:
            pinned.append(case['before'])
    for record in pinned:
        require(sha(PROJECT / record['path']) == record['sha256'],
                'Pinned input changed: ' + record['path'])
    before = image_inventory()
    # Always compare the five targets to the user's original backups, including
    # purely graphical retries on this script. Other images are checked per run.
    for case in b['cases']:
        if 'before' in case:
            before[case['target']] = case['before']['sha256']
    OUT.mkdir(parents=True, exist_ok=True)
    renderer, n4_save = load_style(b)
    results = []
    n2 = None
    for case in b['cases']:
        name = case['case']
        curve = PROJECT / case['curve']['path']
        summary = json.loads((PROJECT / case['summary']['path']).read_text())
        with np.load(curve, allow_pickle=False) as z:
            t, norm = z[case['time_key']].copy(), z['mix_norm'].copy()
            require(t.shape == norm.shape == (case['samples'],), 'Wrong full curve size')
            require(np.isfinite(t).all() and np.isfinite(norm).all() and (norm > 0).all(),
                    'Nonfinite or nonpositive curve')
            require(np.all(np.diff(t) > 0) and [float(t[0]), float(t[-1])] == case['window'],
                    'Wrong full time interval')
            if name.startswith('D'):
                require(z['passed'].all(), 'Polar history contains a failed sample')
        fit = summary[case['fit_key']]
        samples = fit.get('samples', fit.get('points'))
        window = fit.get('window', fit.get('interval'))
        require(samples == len(t) and window == case['window'], 'Fit is not full-window')
        require(fit.get('discarded_samples', 0) == 0 and fit.get('first_frame', 0) == 0,
                'Fit discards samples')
        row = dict(case=name, source=case, fit_copied_from_summary=fit,
                   fit_canonical_sha256=canonical_sha(fit),
                   terminal_norm=float(norm[-1]), initial_scalar_norm=float(norm[0]),
                   r_squared=fit.get('r_squared', fit.get('R_squared')),
                   prefactor=float(np.exp(fit['intercept'])),
                   new_fit_computed=False, scientific_evolution_performed=False)
        if name == 'N2':
            row['rendered'] = False
            n2 = row
            continue
        if name != 'N4':
            original_save = renderer.save
            def observed_save(fig, current, topic):
                preserve_visible_tick_style(fig, current)
                row['plot'] = plot_record(fig, t, norm)
                return original_save(fig, current, topic)
            renderer.save = observed_save
            panel = renderer.curve(name, t, norm, fit, 'mixnorm')
            renderer.save = original_save
        else:
            # Identical N4 norm drawing expressions and typography as n4_plot.py.
            plt.rcParams.update({'font.size': 16})
            fig, ax = plt.subplots(figsize=(8, 6))
            label = r'$\Vert \theta_h \Vert_{\dot{H}^{-1}(\Omega)}$'
            ax.plot(t, norm, color='blue', linewidth=2, label=label)
            prefactor = np.exp(fit['intercept']); slope = fit['slope']
            ax.plot(t, np.exp(fit['intercept'] + slope*t), 'r--', linewidth=2,
                    label=fr'${prefactor:.2f} \times e^{{{slope:.2f}\,t}}$')
            ax.margins(x=0); ax.set_xlabel(r'$t$'); ax.set_ylabel(label)
            ax.set_yscale('log'); ax.legend()
            preserve_visible_tick_style(fig, name)
            row['plot'] = plot_record(fig, t, norm)
            panel = n4_save(fig, OUT, 'mixnorm')
        generated = OUT / Path(panel['file']).name
        reference = PROJECT / case['before']['path']
        with Image.open(generated) as im, Image.open(reference) as old:
            require(im.size == old.size and im.info['dpi'] == old.info['dpi'],
                    'Original image size/DPI changed')
            row['pixels'] = list(im.size)
            row['dpi'] = list(im.info['dpi'])
        row['generated_file'] = str(generated.relative_to(PROJECT))
        row['sha256'] = sha(generated)
        row['target'] = case['target']
        results.append(row)
    require(len(results) == 5, 'Scope must contain exactly five rendered figures')
    changed = [row['generated_file'] for row in results]
    # Public reproduction writes only results/paper_mixnorms; frozen references stay immutable.
    after = image_inventory()
    require(before == after, 'Frozen reference images changed')
    for record in pinned:
        require(sha(PROJECT / record['path']) == record['sha256'], 'Source changed during render')
    font = Path(font_manager.findfont('DejaVu Sans'))
    report = dict(status='FIVE_SAVED_CURVE_PANELS_RENDERED',
                  script_sha256=sha(__file__), bindings_sha256=sha(binding_path),
                  matplotlib_version=matplotlib.__version__, numpy_version=np.__version__,
                  font_file=font.name, font_sha256=sha(font),
                  omitted_unsupported_raster_only_setting=(
                      None if 'image.interpolation_stage' in plt.rcParams
                      else 'image.interpolation_stage=data; no raster artists in these panels'),
                  tick_compatibility='Original visible log minor labels retained with explicit '
                    'minor_thresholds=(1.5,0.4); original C2 x ticks 0.2 through 1.0 retained.',
                  full_window=True, discarded_samples=0, resampled_scientific_pixels=False,
                  solver_calls=0, optimizer_calls=0, norm_evaluations=0, fit_calls=0,
                  tex_or_reply_modified_by_this_script=False,
                  changed_images=changed, other_image_count=len(before)-5,
                  all_other_images_unchanged=True, panels=results,
                  historical_N2_numeric_record_only=n2)
    write(OUT / 'mixnorm_render_record.json', report)
    print(json.dumps({k: report[k] for k in ('status', 'changed_images', 'other_image_count')}, indent=2))


if __name__ == '__main__':
    main()
