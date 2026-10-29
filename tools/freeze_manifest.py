"""Regenerate the package manifest after an intentional, reviewed release change."""
from pathlib import Path
import hashlib,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    path=ROOT/'reproducibility/source_data_identity.json'
    m=json.loads(path.read_text()) if path.exists() else {}
    files={};arrays=[]
    for p in sorted(ROOT.rglob('*')):
        if not p.is_file() or '__pycache__' in p.parts or '.git' in p.parts or p.relative_to(ROOT).parts[0]=='results' or p==path or p==ROOT/'reproducibility/package_validation.json':continue
        rel=str(p.relative_to(ROOT));files[rel]={'sha256':sha(p),'bytes':p.stat().st_size}
        if p.suffix in ['.npz','.npy']:
            obj=np.load(p,allow_pickle=False);keys=list(obj.files) if hasattr(obj,'files') else [None]
            for k in keys:
                a=obj[k] if k is not None else obj
                arrays.append({'path':rel,'key':k,'shape':list(a.shape),'dtype':str(a.dtype),'values_sha256':hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()})
            if hasattr(obj,'close'):obj.close()
    def update(v):
        if isinstance(v,list):return [update(x) for x in v]
        if not isinstance(v,dict):return v
        value={k:update(x) for k,x in v.items()}
        if isinstance(value.get('path'),str) and 'sha256' in value and (ROOT/value['path']).is_file():
            value['sha256']=sha(ROOT/value['path']);value['bytes']=(ROOT/value['path']).stat().st_size
        return value
    m=update(m);m['files']=files;m['array_members']=arrays
    path.write_text(json.dumps(m,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'files':len(files),'arrays':len(arrays),'total_bytes':sum(v['bytes'] for v in files.values())}))
if __name__=='__main__':main()
