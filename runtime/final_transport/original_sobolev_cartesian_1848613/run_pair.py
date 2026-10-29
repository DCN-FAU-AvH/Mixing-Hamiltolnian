from pathlib import Path
import json,subprocess,sys,time,hashlib
here=Path(__file__).resolve().parent
freeze=json.loads((here/'A100_STAGE_MANIFEST.json').read_text())
for name,digest in freeze['sha256'].items():
 if hashlib.sha256((here/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Frozen file changed: '+name)
start=time.monotonic(); results=[]
commands=[['interface_C1', ['--case', 'C1', '--control-path', 'inputs/latest.npz', '--control-key', 'control', '--control-sha256', 'e8631113262b0cf763e641251d6e6d7a6742e2edd0cfcb23e8657b6a179e36d8', '--out', 'outputs/interface_C1']], ['sobolev_C1', ['--case', 'C1', '--archived-sobolev', 'C1', '--out', 'outputs/sobolev_C1']]]
for label,command in commands:
 command=command+['--budget-seconds',str(max(60.,80000-(time.monotonic()-start)))]
 print('EVALUATION_START '+label,flush=True)
 result=subprocess.run([sys.executable,str(here/'run_cartesian_rate.py')]+command,cwd=here)
 results.append(dict(label=label,returncode=result.returncode,elapsed_seconds=time.monotonic()-start))
 (here/'suite_status.json').write_text(json.dumps(results,indent=2)+'\n')
 print('EVALUATION_FINISH '+json.dumps(results[-1]),flush=True)
sys.exit(int(any(r['returncode'] for r in results)))
