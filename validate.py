"""Validate the portable release without importing a GPU numerical runtime."""
import argparse,json
from pathlib import Path
from utils.integrity import validate
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path);a=p.parse_args();result=validate();text=json.dumps(result,indent=2)+'\n'
    if a.out:a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(text)
    print(text,end='')
