"""Reproduce tables and vector plots from every saved sample, without PDE solves."""
from pathlib import Path
import csv,html,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def load_index():return json.loads((ROOT/'data/RELEASE_DATA.json').read_text())
def curve(row):
    with np.load(ROOT/row['curve'],allow_pickle=False) as z:
        t=z['t' if 't' in z.files else 'time'].reshape(-1);v=z['mix_norm'].reshape(-1)
    if len(t)!=row.get('macro_steps',row['fit']['samples']-1)+1 or not np.isfinite(t).all() or not np.isfinite(v).all() or np.any(v<=0) or np.any(np.diff(t)<=0):raise ValueError('Invalid complete curve: '+row['id'])
    return t,v
def fit(t,v):
    x=t-np.mean(t); y=np.log(v); slope=float(np.dot(x,y-np.mean(y))/np.dot(x,x));intercept=float(np.mean(y)-slope*np.mean(t))
    residual=y-(slope*t+intercept);den=float(np.dot(y-y.mean(),y-y.mean()))
    return {'rate':-slope,'intercept':intercept,'r_squared':1-float(np.dot(residual,residual))/den if den else 1.0,'terminal_norm':float(v[-1]),'samples':len(t),'final_time':float(t[-1])}
def rows():
    answer=[]
    for row in load_index()['curves']:
        t,v=curve(row);f=fit(t,v)
        answer.append({'id':row['id'],'role':row['role'],'grid':row['grid'],'time_factor':row.get('time_factor',1),**f})
    return answer
def svg_plot(path,series,title,ylabel,log=False):
    # Every saved point is retained in the polyline. SVG uses no plotting dependency.
    width,height=900,520; left,right,top,bottom=90,35,55,70
    values=[(label,np.asarray(x),np.log(np.asarray(y)) if log else np.asarray(y)) for label,x,y in series]
    xmin=min(float(x.min()) for _,x,_ in values);xmax=max(float(x.max()) for _,x,_ in values)
    ymin=min(float(y.min()) for _,_,y in values);ymax=max(float(y.max()) for _,_,y in values)
    pad=.06*(ymax-ymin or 1);ymin-=pad;ymax+=pad
    sx=lambda x:left+(x-xmin)/(xmax-xmin or 1)*(width-left-right)
    sy=lambda y:height-bottom-(y-ymin)/(ymax-ymin)*(height-top-bottom)
    lines=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">','<rect width="100%" height="100%" fill="white"/>',f'<text x="{left}" y="28" font-family="sans-serif" font-size="20">{html.escape(title)}</text>']
    for x in np.linspace(xmin,xmax,6):
        lines += [f'<line x1="{sx(x):.3f}" y1="{top}" x2="{sx(x):.3f}" y2="{height-bottom}" stroke="#e5e7eb"/>',f'<text x="{sx(x):.3f}" y="{height-bottom+25}" text-anchor="middle" font-family="sans-serif" font-size="13">{x:.2g}</text>']
    for y in np.linspace(ymin,ymax,6):
        lines += [f'<line x1="{left}" y1="{sy(y):.3f}" x2="{width-right}" y2="{sy(y):.3f}" stroke="#e5e7eb"/>',f'<text x="{left-10}" y="{sy(y)+5:.3f}" text-anchor="end" font-family="sans-serif" font-size="13">{y:.3g}</text>']
    palette=['#1261a0','#c23636','#19805f','#a064c0']
    for i,(label,x,y) in enumerate(values):
        color=palette[i%len(palette)];points=' '.join(f'{sx(a):.3f},{sy(b):.3f}' for a,b in zip(x,y))
        lines += [f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="1.8"/>',f'<text x="{left+15}" y="{top+20+i*21}" fill="{color}" font-family="sans-serif" font-size="14">{html.escape(label)}</text>']
    lines += [f'<text x="{width/2}" y="{height-16}" text-anchor="middle" font-family="sans-serif" font-size="16">Time</text>',f'<text x="20" y="{height/2}" transform="rotate(-90 20 {height/2})" text-anchor="middle" font-family="sans-serif" font-size="16">{html.escape(ylabel)}</text>','</svg>']
    path.write_text('\n'.join(lines)+'\n')
def reproduce(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);table=rows()
    (out/'transport_table.json').write_text(json.dumps(table,indent=2)+'\n')
    with (out/'transport_table.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    index=load_index();byid={r['id']:r for r in index['curves']}
    groups={'C1':['cartesian_C1','cartesian_SobC1_base500'],'C2':['cartesian_C2','cartesian_SobC2_base500'],'D1':['polar_interface_D1','polar_sobolev_D1'],'D2':['polar_interface_D2','polar_sobolev_D2'],'historical_N2_N4':['historical_N2','historical_N4']}
    for case,ids in groups.items():
        series=[(i,*curve(byid[i])) for i in ids]
        svg_plot(out/(case+'_mixnorm.svg'),series,case+' — final saved transport curves','ln(mix-norm)',True)
    for key,rel in index['controls'].items():
        u=np.load(ROOT/rel,allow_pickle=False);T=5 if len(u)==5000 else 1;t=np.arange(len(u))*T/len(u)
        svg_plot(out/(key+'_control.svg'),[(f'u{i+1}',t,u[:,i]) for i in range(u.shape[1])],key+' — saved control','Coefficient')
    for case in ['C1','C2','D1','D2','N2','N4']:
        p=ROOT/(f'data/display/{case}/length_series.npz' if case in ['C1','C2','D1','D2'] else f'data/historical_{case}/display_length_series.npz')
        with np.load(p,allow_pickle=False) as z:
            t=z['t']; key=next(k for k in ['length','lengths','length_series'] if k in z.files);y=z[key]
        svg_plot(out/(case+'_display_length.svg'),[('Redistributed display markers',t,y)],case+' — display length (not material objective)','Display length')
    return {'output':str(out),'curves':len(table),'figures':len(list(out.glob('*.svg'))),'numerical_execution':False}
