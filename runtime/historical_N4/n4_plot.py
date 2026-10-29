"""Draw saved N4 results in the manuscript's existing N4 panel style.

Only the ordinary display-length fit is new.  Mix-norm fit coefficients are
supplied by the caller and are never recomputed here.  No scientific solver is
imported.  Original paper PNG dimensions/DPI and crop offsets are retained.
"""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.transforms import Bbox
import numpy as np
from PIL import Image
from n4_colormap import parula

CANVAS = {'interface':(693,693,150,None,None),
          'theta':(1232,1232,200,None,None),
          'interface_length':(726,535,100,10,81),
          'controls':(740,535,100,10,95),
          'mixnorm':(751,537,100,10,146)}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write(path, value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def _save(fig, out, topic):
    kind='interface' if topic.startswith('interface_t') else 'theta' if topic.startswith('theta_t') else topic
    width,height,dpi,row,left=CANVAS[kind]
    fig.set_dpi(dpi)
    fig.canvas.draw()
    if row is None:
        box=fig.get_tightbbox(fig.canvas.get_renderer())
        bbox=Bbox.from_bounds(box.x0,box.y0,width/dpi+1e-9,height/dpi+1e-9)
    else:
        box=fig.axes[0].get_window_extent(fig.canvas.get_renderer())
        x0=(box.x0-left)/dpi
        y1=(box.y1+row)/dpi
        bbox=Bbox.from_bounds(x0,y1-height/dpi,width/dpi+1e-9,height/dpi+1e-9)
        for _ in range(4):
            tight=fig.axes[0].get_tightbbox(fig.canvas.get_renderer())
            sl=max(0.,bbox.x0*dpi+8-tight.x0)
            sr=max(0.,tight.x1-(bbox.x1*dpi-8))
            sb=max(0.,bbox.y0*dpi+8-tight.y0)
            st=max(0.,tight.y1-(bbox.y1*dpi-8))
            if max(sl,sr,sb,st)<.01:
                break
            p=fig.axes[0].get_position()
            fw,fh=fig.get_size_inches()*dpi
            fig.axes[0].set_position([p.x0+sl/fw,p.y0+sb/fh,p.width-(sl+sr)/fw,p.height-(sb+st)/fh])
            fig.canvas.draw()
    path=out/f'cellular_n4_{topic}.png'
    fig.savefig(path,dpi=dpi,bbox_inches=bbox,pad_inches=0,format='png')
    plt.close(fig)
    with Image.open(path) as image:
        if image.size!=(width,height):
            raise ValueError('N4 figure canvas mismatch: '+str(path))
    return {'file':str(path),'name':path.name,'sha256':_sha(path),
            'pixels':[width,height],'dpi':dpi,'topic':topic}


def _length_fit(out, time, length, source):
    """Persist one fit; later purely graphical retries reuse its saved values."""
    path=out/'length_fit.json'
    digest=_sha(source)
    if path.exists():
        fit=json.loads(path.read_text())
        if fit['source_npz_sha256']!=digest:
            raise RuntimeError('Saved N4 length fit belongs to another source')
        return fit
    if not (len(time)==len(length)==1001 and np.isfinite(length).all() and (length>0).all()):
        raise ValueError('Full positive finite N4 length history required')
    y=np.log(length)
    x=time-time.mean()
    slope=float(np.dot(x,y-y.mean())/np.dot(x,x))
    intercept=float(y.mean()-slope*time.mean())
    total=float(np.sum((y-y.mean())**2))
    r2=None if total==0. else float(1-np.sum((y-(intercept+slope*time))**2)/total)
    fit={'method':'equal-weight full-window least squares of log(L_disp) against physical time',
         'source_npz_sha256':digest,'source_npz':str(source),'samples':len(time),
         'window':[float(time[0]),float(time[-1])],'slope':slope,'intercept':intercept,
         'r_squared':r2,'terminal_length':float(length[-1]),
         'ordinary_display_length':True,'optimizer_length_replaced':False,
         'geometric_or_asymptotic_convergence_claimed':False}
    _write(path,fit)
    return fit


def render_paper_panels(out, controls_numpy, times, norms, norm_fits):
    """Read out's display archives; write 15 PNGs under out/paper_panels.

    out is the directory passed to n4_display.evaluate_display.  times/norms
    are the caller's saved scalar-report arrays, and norm_fits its saved fits.
    """
    out=Path(out)
    controls=np.asarray(controls_numpy,dtype=np.float64)
    times=np.asarray(times,dtype=np.float64).reshape(-1)
    norms=np.asarray(norms,dtype=np.float64).reshape(-1)
    if controls.shape!=(1000,4) or times.shape!=(1001,) or norms.shape!=(1001,):
        raise ValueError('N4 plotting requires controls[1000,4] and 1001 scalar samples')
    if not (np.isfinite(controls).all() and np.isfinite(times).all()):
        raise ValueError('Nonfinite N4 plotting inputs')
    report=json.loads((out/'display_summary.json').read_text())
    if not report.get('completed') or report.get('status')!='COMPLETED':
        raise ValueError('N4 display must finish successfully before plotting')
    control_sha=hashlib.sha256(controls.tobytes()).hexdigest()
    if control_sha!=report['control_sha256_raw']:
        raise ValueError('N4 plotting control differs from displayed control')
    source=out/'case_snapshots.npz'
    length_source=out/'length_series.npz'
    for path in [source,length_source]:
        if _sha(path)!=report['files'][path.name]:
            raise ValueError('N4 display archive hash mismatch: '+str(path))
    protected={str(p):_sha(p) for p in [source,length_source,out/'display_summary.json']}
    with np.load(source,allow_pickle=False) as data:
        interface=data['interface']
        density=data['density']
        frame_times=data['times']
        if interface.shape!=(6,2,200000) or density.shape!=(6,500,500):
            raise ValueError('Unexpected N4 snapshot shape')
        if not np.array_equal(frame_times,np.arange(6)*.2):
            if not np.allclose(frame_times,np.arange(6)*.2,rtol=0,atol=1e-15):
                raise ValueError('Unexpected N4 frame times')
    with np.load(length_source,allow_pickle=False) as data:
        lt,ll=data['t'],data['length']
    if not np.allclose(lt,times,rtol=0,atol=1e-12):
        raise ValueError('N4 physical-time grids differ')
    panels=out/'paper_panels'
    panels.mkdir(exist_ok=True)
    plt.rcdefaults()
    plt.rcParams['agg.path.chunksize']=10000
    if 'image.interpolation_stage' in plt.rcParams:
        plt.rcParams['image.interpolation_stage']='data'
    files=[]
    for k,xy in enumerate(interface):
        fig,ax=plt.subplots(figsize=(6,6),dpi=150)
        ax.plot(xy[0],xy[1],color='red',linewidth=2)
        ax.plot([0,1,1,0,0],[0,0,1,1,0],'k-',linewidth=2)
        ax.set_xlim(0,1);ax.set_ylim(0,1)
        ax.axis('off');ax.set_aspect('equal',adjustable='box')
        files.append(_save(fig,panels,f'interface_t{k}'))
    normalization=colors.Normalize(vmin=float(density[0].min()),vmax=float(density[0].max()))
    for k,field in enumerate(density):
        fig,ax=plt.subplots(figsize=(8,8),dpi=200)
        ax.imshow(field,extent=(0,1,0,1),origin='lower',cmap=parula,
                  interpolation='bicubic',norm=normalization)
        ax.axis('off')
        files.append(_save(fig,panels,f'theta_t{k}'))
    fit=_length_fit(out,lt,ll,length_source)
    plt.rcParams.update({'font.size':14})
    fig,ax=plt.subplots(figsize=(8,6))
    label=r'$\mathcal{L}_{\mathrm{disp}}(t)$'
    ax.plot(lt,ll,color='blue',linewidth=2,label=label)
    prefactor=np.exp(fit['intercept']);slope=fit['slope']
    ax.plot(lt,np.exp(fit['intercept']+slope*lt),'r--',linewidth=2,
            label=fr'${prefactor:.2f} \times e^{{{slope:.2f}\,t}}$')
    ax.margins(x=0);ax.set_xlabel(r'$t$');ax.set_ylabel(label)
    ax.set_yscale('log');ax.legend()
    files.append(_save(fig,panels,'interface_length'))
    fig,ax=plt.subplots(figsize=(8,6))
    for k,color in enumerate(['red','blue','green','orange']):
        ax.plot(times,np.append(controls[:,k],controls[-1,k]),color=color,label=rf'$u_{k+1}(t)$')
    ax.margins(x=0);ax.set_xlim(times[0],times[-1])
    ax.set_xlabel(r'$t$');ax.set_ylabel(r'$u_k(t)$');ax.legend()
    files.append(_save(fig,panels,'controls'))
    plt.rcParams.update({'font.size':16})
    fig,ax=plt.subplots(figsize=(8,6))
    label=r'$\Vert \theta_h \Vert_{\dot{H}^{-1}(\Omega)}$'
    ax.plot(times,norms,color='blue',linewidth=2,label=label)
    nf=norm_fits['full_window']
    if nf['status']=='DEFINED':
        if nf['first_index']!=0 or nf['samples']!=1001:
            raise ValueError('N4 paper norm fit must use its saved full window')
        prefactor=np.exp(nf['intercept']);slope=nf['slope']
        ax.plot(times,np.exp(nf['intercept']+slope*times),'r--',linewidth=2,
                label=fr'${prefactor:.2f} \times e^{{{slope:.2f}\,t}}$')
    else:
        ax.text(.02,.03,'Saved full-window fit undefined',transform=ax.transAxes,fontsize=9)
    ax.margins(x=0);ax.set_xlabel(r'$t$');ax.set_ylabel(label)
    ax.set_yscale('log');ax.legend()
    files.append(_save(fig,panels,'mixnorm'))
    if any(_sha(path)!=digest for path,digest in protected.items()):
        raise RuntimeError('N4 plotting changed source arrays')
    result={'status':'COMPLETED','completed':True,'files':files,'panel_count':len(files),
            'source_hashes':protected,'control_sha256_raw':control_sha,
            'length_fit':fit,'all_saved_norm_fits':norm_fits,'norm_refits':0,
            'style':'original N4 main.pdf: parula density, red interface/black boundary, blue data/red dashed fit; controls red/blue/green/orange',
            'original_canvas_pixels_dpi':CANVAS,'source_arrays_unchanged':True}
    _write(out/'paper_figures.json',result)
    return result
