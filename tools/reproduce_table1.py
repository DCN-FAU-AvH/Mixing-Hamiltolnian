"""Regenerate paper Table 1 values from archived timing fields and final curves."""
from pathlib import Path
import csv,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.saved import load_index,rows

def main():
    index=load_index();curves={r['id']:r for r in rows()};table=[]
    for case in ['C1','C2','D1','D2']:
        i=next(r for r in index['interface_optimizations'] if r['case']==case)
        s=next(r for r in index['sobolev_optimizations'] if r['case']==case);timing=s['historical_solver_and_stop']
        seconds=timing.get('optimizer_wall_seconds',timing.get('computation_seconds'))
        ii=('cartesian_'+case) if case.startswith('C') else ('polar_interface_'+case)
        si=('cartesian_Sob'+case+'_base500') if case.startswith('C') else ('polar_sobolev_'+case)
        table.append({'case':case,'interface_seconds':i['optimizer_seconds'],'sobolev_seconds':seconds,'measured_time_ratio':seconds/i['optimizer_seconds'],'interface_rate':curves[ii]['rate'],'sobolev_rate':curves[si]['rate'],'interface_stop':i['termination']['status'],'interface_projected_residual':i['termination']['projected_residual'],'sobolev_stop':timing.get('status',timing.get('original_stop_reason'))})
    out=ROOT/'results/table1';out.mkdir(parents=True,exist_ok=True)
    (out/'table1.json').write_text(json.dumps(table,indent=2)+'\n')
    with (out/'table1.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    print(json.dumps(table,indent=2))
if __name__=='__main__':main()
