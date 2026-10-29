"""Exactly the two predeclared material runs; no scheduler call."""
from pathlib import Path
import argparse,json,os,subprocess,sys,time
from run_material import HERE,check_sources,write
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--expected-source-manifest',required=True);p.add_argument('--budget',type=float,default=20000);a=p.parse_args()
    check_sources(a.expected_source_manifest)
    if not 0<a.budget<=80000 or not os.environ.get('SLURM_JOB_ID','').isdigit():raise ValueError('Numeric Slurm job and≤80000s suite budget required')
    out=a.out.resolve()
    if out.is_relative_to(HERE):raise ValueError('Output outside source required')
    out.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    s=dict(job_id=os.environ['SLURM_JOB_ID'],source_manifest_sha256=a.expected_source_manifest,status='RUNNING',variants=[])
    for repeat in [1,2]:
        remaining=a.budget-(time.monotonic()-start);v=dict(markers=400000,repeat=repeat,status='NOT_RUN');s['variants'].append(v);write(out/'suite_summary.json',s)
        if remaining<=0:v['status']='NOT_RUN_RESOURCE_LIMIT';continue
        cmd=[sys.executable,str(HERE/'run_material.py'),'--repeat',str(repeat),'--out',str(out/('C1_N400000_repeat%d'%repeat)),
             '--expected-source-manifest',a.expected_source_manifest,'--budget',str(remaining)]
        with (out/('repeat%d.log'%repeat)).open('w') as log:
            proc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=False)
        v.update(returncode=proc.returncode,status='PROCESS_COMPLETED' if proc.returncode==0 else 'PROCESS_FAILED_RETAINED')
        write(out/'suite_summary.json',s)
    s['seconds']=time.monotonic()-start;s['status']='TWO_VARIANTS_COMPLETED_NOT_CERTIFIED' if all(v['status']=='PROCESS_COMPLETED' for v in s['variants']) else 'PARTIAL_OR_FAILED_RETAINED';write(out/'suite_summary.json',s)
    return 0 if s['status']=='TWO_VARIANTS_COMPLETED_NOT_CERTIFIED' else 2
if __name__=='__main__':raise SystemExit(main())
