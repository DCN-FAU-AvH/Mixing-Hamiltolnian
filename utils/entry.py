"""Explicit portable dispatch to frozen scientific source folders."""
from pathlib import Path
import argparse,json,os,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
def command(task,case,method,out,variant='base',job=None):
    runtime=ROOT/'runtime'; cmd=[sys.executable];job=job or os.environ.get('SLURM_JOB_ID','ALLOCATED_SLURM_JOB_ID')
    if task=='optimize':
        if method=='sobolev':
            p=runtime/'original_sobolev'/case/('run_original_sobolev.py' if case.startswith('C') else 'main.py')
            return cmd+[str(p),'--case',case,'--out',str(out)]
        if case in ('N2','N4'):
            p=runtime/('historical_'+case)/('run_n4.py' if case=='N4' else 'run_optimized_interface.py')
            return cmd+[str(p)]+([] if case=='N4' else ['--case','C1'])+['--out',str(out)]
        config={'C1':(.1,.5),'C2':(.1,.5),'D1':(10,50),'D2':(5,25)}[case]
        c=cmd+[str(runtime/'original_interface'/case/'run_optimize.py'),'--case',case,'--out',str(out),'--updates','100','--budget','80000','--trial-l2',str(config[0]),'--trial-component-bound',str(config[1])]
        if case.startswith('D'):c+=['--origin','initial','--backend','support_pruned','--policy','manuscript_pr','--step-policy','l2_step_memory_all']
        return c
    final=runtime/'final_transport'; grid='1000' if variant=='grid1000' else '500';factor='2' if variant=='dt_half' else '1'
    if case.startswith('D'):
        source=final/('polar_compatible_flux_1848984' if variant=='base' else 'final_refinements_1851076/polar')
        return cmd+[str(source/'run_compatible_rate.py'),'--control',str(source/'inputs'/f'{method}_{case}.npy'),'--label',method+'_'+case,'--grid',grid,'--time-factor',factor,'--out',str(out),'--budget','80000']
    if method=='sobolev':
        return cmd+[str(final/'cartesian_sobolev_1848681/run_refinement.py'),'--case','Sob'+case,'--grid',grid,'--time-factor',factor,'--expected-job-id',job,'--out',str(out),'--budget-seconds','80000']
    if variant=='base':
        return cmd+[str(final/'cartesian_interval_1849000/run_interval_control.py'),'--case',case,'--expected-job-id',job,'--out',str(out),'--budget-seconds','80000']
    if case in ('N2','N4'):raise ValueError('The final index includes only the base historical transport pair')
    return cmd+[str(final/'final_refinements_1851076/cartesian/run_interval_control.py'),'--case',case,'--grid',grid,'--time-factor',factor,'--expected-job-id',job,'--out',str(out),'--budget-seconds','80000']
def main(family='cartesian'):
    choices={'cartesian':['C1','C2'],'polar':['D1','D2'],'historical':['N2','N4']}[family]
    p=argparse.ArgumentParser(description='29 October 2026 paper release: saved data by default; explicit GPU scientific tasks.')
    p.add_argument('--task',choices=['saved','verify','optimize','evaluate'],default='saved');p.add_argument('--case',choices=choices,default=choices[-1] if family=='historical' else choices[0]);p.add_argument('--method',choices=['interface','sobolev'],default='interface');p.add_argument('--variant',choices=['base','dt_half','grid1000'],default='base');p.add_argument('--out',type=Path,default=Path('results/saved'));p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    if a.task=='verify':
        from utils.integrity import validate
        print(json.dumps(validate(),indent=2));return 0
    if a.task=='saved':
        if a.dry_run:print(json.dumps({'numerical_execution':False,'task':'saved','output':str(a.out.resolve())}));return 0
        from utils.saved import reproduce
        print(json.dumps(reproduce(a.out),indent=2));return 0
    if family=='historical' and a.method!='interface':p.error('Historical N2/N4 are retained interface controls')
    out=a.out.resolve()
    if a.out==Path('results/saved'):p.error('Supply --out with a fresh directory for scientific tasks')
    c=command(a.task,a.case,a.method,out,a.variant)
    if a.dry_run:print(json.dumps({'numerical_execution':False,'command':c,'cwd':str(ROOT),'source_role':'historical original Sobolev optimization' if a.method=='sobolev' and a.task=='optimize' else a.task},indent=2));return 0
    from utils.integrity import verify_files
    verify_files()
    if out.exists():p.error('Scientific execution requires a new output directory')
    if 'ALLOCATED_SLURM_JOB_ID' in c:p.error('This frozen evaluator requires its original allocated Slurm job identity (SLURM_JOB_ID)')
    return subprocess.run(c,cwd=ROOT,check=False).returncode
