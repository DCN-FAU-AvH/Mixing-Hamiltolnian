from pathlib import Path
import argparse, hashlib, json, os, subprocess, sys, time
import torch
p=argparse.ArgumentParser(); p.add_argument('--case',choices=['D1','D2'],required=True); p.add_argument('--out',required=True)
a=p.parse_args(); here=Path(__file__).resolve().parent
if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
name=torch.cuda.get_device_name(0)
if 'A100' not in name: raise RuntimeError('This run explicitly requires A100: '+name)
record=dict(case=a.case,device=name,torch=torch.__version__,cuda=torch.version.cuda,slurm_job_id=os.environ.get('SLURM_JOB_ID'),host=os.uname().nodename,started_unix=time.time(),scientific_update_budget=100,allocation_wall_time='24:00:00',optimizer_wall_budget_seconds=80000,rate_wall_budget_seconds=80000)
(here/'a100_hardware.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record),flush=True)
command=[sys.executable,str(here/'run_interface.py'),'--case',a.case,'--out',a.out,'--budget','80000']
result=subprocess.run(command,cwd=here)
record.update(returncode=result.returncode,finished_unix=time.time()); (here/'a100_hardware.json').write_text(json.dumps(record,indent=2)+'\n')
sys.exit(result.returncode)
