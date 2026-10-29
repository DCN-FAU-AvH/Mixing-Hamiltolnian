"""Offline pinned-input renderer: sixty original-style panels and one overview."""
from pathlib import Path
import argparse
import datetime
import importlib.util
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors, font_manager
from matplotlib.transforms import Bbox
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from validate_inputs import Inputs, CASES, require, sha, validate_all


ROOT = Path(__file__).resolve().parent
PREFIX = dict(C1='cellular_constant', C2='cellular_oscillatory',
              D1='doswell_constant', D2='doswell_oscillatory')


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def check_bundle():
    path = ROOT / 'SOURCE_MANIFEST.json'
    manifest = json.loads(path.read_text())
    for name, expected in manifest['files'].items():
        target = (ROOT/name).resolve()
        require(target.is_relative_to(ROOT) and sha(target) == expected,
                'Renderer source/style bundle changed: ' + name)
    return sha(path)


class Renderer:
    def __init__(self, out, style):
        self.out = Path(out)
        self.style = style
        cmap_path = ROOT/style['colormap']['file']
        require(sha(cmap_path) == style['colormap']['sha256'], 'Frozen colormap changed')
        spec = importlib.util.spec_from_file_location('frozen_paper_colormap', cmap_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.parula = module.parula

    def configure(self):
        plt.rcdefaults()
        plt.rcParams['agg.path.chunksize'] = 10000
        plt.rcParams['image.interpolation_stage'] = 'data'

    def save(self, fig, case, topic):
        """Same crop calculations as frozen render_current_figures.py.

        Width/height/DPI and the dark-pixel crop anchor were extracted from the
        original reference PNG and SHA-bound in STYLE_MANIFEST.json. No old
        scientific pixels are copied into any generated panel.
        """
        record = self.style['panels'][case][topic]
        width, height = record['pixels']
        dpi = record['dpi']
        fig.set_dpi(dpi)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        if topic in ('interface_length', 'mixnorm', 'controls'):
            row = record['crop_anchor']['top_dark_row']
            left = record['crop_anchor']['left_dark_column']
            box = fig.axes[0].get_window_extent(renderer)
            x0, y1 = (box.x0-left)/dpi, (box.y1+row)/dpi
            bbox = Bbox.from_bounds(x0, y1-height/dpi, width/dpi+1e-9, height/dpi+1e-9)
            for _ in range(4):
                tight = fig.axes[0].get_tightbbox(fig.canvas.get_renderer())
                sl = max(0., bbox.x0*dpi+8-tight.x0)
                sr = max(0., tight.x1-(bbox.x1*dpi-8))
                sb = max(0., bbox.y0*dpi+8-tight.y0)
                st = max(0., tight.y1-(bbox.y1*dpi-8))
                if max(sl, sr, sb, st) < .01:
                    break
                pos = fig.axes[0].get_position()
                fw, fh = fig.get_size_inches()*dpi
                fig.axes[0].set_position([pos.x0+sl/fw, pos.y0+sb/fh,
                    pos.width-(sl+sr)/fw, pos.height-(sb+st)/fh])
                fig.canvas.draw()
        else:
            box = fig.get_tightbbox(renderer)
            bbox = Bbox.from_bounds(box.x0, box.y0, width/dpi+1e-9, height/dpi+1e-9)
        path = self.out/f'{PREFIX[case]}_{topic}.png'
        fig.savefig(path, dpi=dpi, bbox_inches=bbox, pad_inches=0, format='png')
        plt.close(fig)
        with Image.open(path) as im:
            require(im.size == (width, height), 'Rendered canvas dimensions changed')
            actual_dpi = list(im.info['dpi'])
        return dict(file=path.name, sha256=sha(path), case=case, topic=topic,
                    pixels=[width, height], dpi=actual_dpi,
                    reference_png_sha256=record['sha256'], scientific_panel_resampled=False)

    def snapshots(self, case, data):
        files = []
        polar = case[0] == 'D'
        theta = data['density']
        norm = colors.Normalize(vmin=float(theta[0].min()), vmax=float(theta[0].max()))
        for k, xy in enumerate(data['interface']):
            fig, ax = plt.subplots(figsize=(6,6), dpi=150)
            ax.plot(xy[0], xy[1], color='red', linewidth=2)
            if polar:
                angle = np.linspace(0,2*np.pi,200)
                ax.plot(.5*np.cos(angle), .5*np.sin(angle), 'k-', linewidth=2)
                ax.set_xlim(-.525,.525); ax.set_ylim(-.525,.525)
            else:
                ax.plot([0,1,1,0,0], [0,0,1,1,0], 'k-', linewidth=2)
                ax.set_xlim(0,1); ax.set_ylim(0,1)
            ax.axis('off'); ax.set_aspect('equal', adjustable='box')
            files.append(self.save(fig,case,f'interface_t{k}'))
        for k, field in enumerate(theta):
            if polar:
                fig = plt.figure(figsize=(8,8),dpi=150)
                ax = fig.add_subplot(111,projection='polar')
                r = (data['r_faces'][:-1]+data['r_faces'][1:])/2
                phi = (data['phi_faces'][:-1]+data['phi_faces'][1:])/2
                wrapped = np.concatenate([field,field[:,:1]],axis=1)
                phi = np.concatenate([phi,[phi[0]+2*np.pi]])
                center = np.full((1,wrapped.shape[1]),np.mean(wrapped[0]))
                full = np.concatenate([center,wrapped],axis=0)
                pp,rr = np.meshgrid(phi,np.concatenate([[0.],r]))
                ax.pcolormesh(pp,rr,full,cmap=self.parula,shading='gouraud',norm=norm,
                              edgecolors='none',rasterized=True)
                ax.set_yticklabels([]); ax.set_xticklabels([]); ax.grid(False)
                ax.spines['polar'].set_visible(False)
            else:
                fig,ax = plt.subplots(figsize=(8,8),dpi=200)
                ax.imshow(field,extent=(0,1,0,1),origin='lower',cmap=self.parula,
                          interpolation='bicubic',norm=norm)
                ax.axis('off')
            files.append(self.save(fig,case,f'theta_t{k}'))
        return files

    def control(self,case,t,u):
        plt.rcParams.update({'font.size':14})
        fig,ax = plt.subplots(figsize=(8,6))
        ax.plot(t,np.append(u[:,0],u[-1,0]),color='red',label=r'$u_1(t)$')
        ax.plot(t,np.append(u[:,1],u[-1,1]),color='blue',label=r'$u_2(t)$')
        ax.margins(x=0); ax.set_xlim(t[0],t[-1])
        ax.set_xlabel(r'$t$'); ax.set_ylabel(r'$u_1(t)$ & $u_2(t)$'); ax.legend()
        return self.save(fig,case,'controls')

    def curve(self,case,t,values,fit,topic):
        is_length = topic == 'interface_length'
        plt.rcParams.update({'font.size':14 if is_length else 16})
        fig,ax = plt.subplots(figsize=(8,6))
        label = r'$\mathcal{L}_{\mathrm{disp}}(t)$' if is_length else r'$\Vert \theta_h \Vert_{\dot{H}^{-1}(\Omega)}$'
        ax.plot(t,values,label=label,color='b',linewidth=2)
        slope,intercept = fit['slope'],fit['intercept']
        prefactor = np.exp(intercept)
        ax.plot(t,prefactor*np.exp(slope*t),'r--',linewidth=2,
                label=fr'${prefactor:.2f} \times e^{{{slope:.2f}\,t}}$')
        ax.margins(x=0); ax.set_xlabel(r'$t$'); ax.set_ylabel(label)
        ax.set_yscale('log'); ax.legend()
        return self.save(fig,case,topic)

    def overview(self,files,values):
        topics = ('interface_t5','theta_t5','interface_length','mixnorm','controls')
        columns = ('Interface at T','Scalar at T','Display length','Mixing norm','Controls')
        width,row_height,top = 3000,460,90
        canvas = Image.new('RGB',(width,top+4*row_height),'white')
        draw = ImageDraw.Draw(canvas)
        fontpath = font_manager.findfont('DejaVu Sans')
        title = ImageFont.truetype(fontpath,26); label = ImageFont.truetype(fontpath,20)
        draw.text((15,10),'A100 interface C1 / C2 / D1 / D2 — verified saved data',font=title,fill='black')
        for col,name in enumerate(columns):
            draw.text((col*600+20,52),name,font=label,fill='black')
        lookup = {(r['case'],r['topic']):r['file'] for r in files}
        for row,case in enumerate(CASES):
            result = values[case]
            r2 = result['length_fit']['r_squared']
            r2_text = 'undefined' if r2 is None else f'{r2:.4g}'
            text = (f"{case}   rate={result['rate']['rate']:.6g}   "
                    f"updates={result['optimizer']['accepted_updates']}/{result['optimizer']['requested_update_budget']}   "
                    f"projected residual={result['optimizer']['projected_residual']:.5g}   "
                    f"stationary={result['optimizer']['stationarity_met']}   "
                    f"stop={result['optimizer']['status']}   "
                    f"display fit R2={r2_text}")
            y = top+row*row_height
            draw.text((15,y),text,font=label,fill='black')
            for col,topic in enumerate(topics):
                with Image.open(self.out/lookup[case,topic]) as im:
                    im.thumbnail((580,410))
                    canvas.paste(im,(col*600+(600-im.width)//2,y+35+(410-im.height)//2))
        path = self.out/'four_case_overview.png'
        canvas.save(path,format='PNG')
        return dict(file=path.name,sha256=sha(path),pixels=list(canvas.size),
                    overview_only_resampled_thumbnails=True)


def paper_values(results,inputs,source_sha):
    cases = {}
    for case,data in results.items():
        opt,rate,sob = data['optimizer'],data['rate'],data['sobolev']
        cases[case] = dict(optimizer=opt,interface_rate=rate,display_length=data['length_fit'],
            sobolev_reference=sob,certificates=data['certificates'],
            gradient_qualification=data['gradient_qualification'],
            table_row=dict(case=case,interface_optimizer_seconds=opt['optimizer_seconds'],
                interface_rate=rate['rate'],sobolev_optimizer_seconds=sob['optimizer_seconds'],sobolev_rate=sob['rate'],
                interface_terminal_norm=rate['terminal_norm'],sobolev_terminal_norm=sob['terminal_norm'],
                interface_to_sobolev_rate_ratio=rate['rate']/sob['rate'] if sob['rate'] != 0 else None,
                sobolev_to_interface_time_ratio=sob['optimizer_seconds']/opt['optimizer_seconds'],
                equal_budget_or_equal_stationarity_comparison=False,
                timing_scopes_identical=opt['timing_scope']==sob['timing_scope']),
            parameters=dict(optimizer_markers=100000,display_markers=200000,scalar_grid=[500,500],
                T=float(data['time'][-1]),dt=.001,steps=len(data['time'])-1,
                snapshots=data['snapshots']['times'].tolist(),
                display_coordinates='origin-centered disc' if case[0]=='D' else 'unit square',
                display_scalar='backward characteristic; separate from FV norm data'))
        cases[case]['minimal_text_updates'] = [
            dict(topic='display_length_fit', slope=data['length_fit']['slope'],
                 r_squared=data['length_fit']['r_squared'], window=[0.,float(data['time'][-1])],
                 instruction='Use full-window descriptive log-linear slope and report R-squared. Do not write near-exponential growth; do not omit early stretching or change the fitted window.'),
            dict(topic='optimization_termination', status=opt['status'],
                 software_completed=opt['software_completed'], accepted_updates=opt['accepted_updates'],
                 requested_update_budget=opt['requested_update_budget'], projected_residual=opt['projected_residual'],
                 instruction='State the actual accepted updates and stopping reason. Preserve software failure and nonstationarity even when a valid endpoint is independently certified.'),
            dict(topic='rate_and_comparison', instruction='Update the rate, initial/terminal norms and table from this bound full curve; retain unequal control-budget and timing-scope caveats.')]
    return dict(schema='FOUR_CASE_PAPER_VALUES_v1',status='VERIFIED_INPUTS',
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        source_manifest_sha256=source_sha,input_manifest_sha256=sha(inputs.path),
        inputs=inputs.hashes,cases=cases,
        caveats=['Numerical full-curve completion does not mean optimizer stationarity.',
            'Sobolev and interface control budgets/stopping and timing scopes are not generally identical.',
            'Fresh Sobolev certification does not erase historical failed snapshot-reproduction gates.',
            'Display length is the redistributed200k open polyline; objective uses100k fixed material markers.',
            'Characteristic scalar pictures are separate from the finite-volume scalar used for mixing norms.'],
        manuscript_modified=False,original_figures_modified=False,solver_calls=0,
        fit_policy='Saved full-window coefficients plotted; centered OLS recomputed only for verification')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path,help='A new output directory; never the manuscript image directory')
    parser.add_argument('--validate-only',action='store_true',help='Write JSON validation and paper values, no PNG')
    args = parser.parse_args()
    source_sha = check_bundle()
    inputs = Inputs(args.manifest)
    # Every case is fully qualified before creating even the first panel.
    results = validate_all(inputs)
    require(check_bundle() == source_sha,'Renderer changed during validation')
    out = args.out.resolve()
    require(not out.exists(),'Output directory must be new')
    out.mkdir(parents=True,exist_ok=False)
    values = paper_values(results,inputs,source_sha)
    record = dict(status='VALIDATING_COMPLETE',panels=[],overview=None,
                  source_manifest_sha256=source_sha,input_manifest_sha256=sha(inputs.path))
    try:
        if not args.validate_only:
            style = json.loads((ROOT/'STYLE_MANIFEST.json').read_text())
            renderer = Renderer(out,style)
            for case in CASES:
                data = results[case]
                renderer.configure()
                records = renderer.snapshots(case,data['snapshots'])
                records.append(renderer.control(case,data['time'],data['control']))
                records.append(renderer.curve(case,data['time'],data['norm'],data['rate'],'mixnorm'))
                records.append(renderer.curve(case,data['time'],data['length'],data['length_fit'],'interface_length'))
                require(len(records)==15,'Wrong per-case panel count')
                record['panels'].extend(records)
                print(case+': 15 original-size panels rendered',flush=True)
            require(len(record['panels'])==60,'Wrong total panel count')
            record['overview'] = renderer.overview(record['panels'],results)
        require(inputs.preserved(),'Pinned inputs changed during rendering')
        require(check_bundle()==source_sha,'Renderer/style source changed during rendering')
        record['status'] = 'INPUTS_VERIFIED_NO_RENDER' if args.validate_only else 'COMPLETE_60_PANELS_AND_OVERVIEW'
        values['status'] = record['status']
        values['source_preservation_passed'] = True
        write_json(out/'paper_values.json',values)
        record['paper_values_sha256'] = sha(out/'paper_values.json')
    except Exception as error:
        record.update(status='RENDER_FAILED_NOT_FOR_PAPER',error=repr(error))
        write_json(out/'render_manifest.json',record)
        raise
    write_json(out/'render_manifest.json',record)
    return 0


if __name__ == '__main__':
    sys.exit(main())
