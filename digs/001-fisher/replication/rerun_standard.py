"""Restore unmodified test denominators from the two official Google Speech Commands v2 files."""
from rerun import *
def run(root,archive,test):
    assert root!=HERE and HERE not in root.parents and root not in HERE.parents
    root.mkdir(exist_ok=True,parents=True)
    prep=root/'prepared';cache=root/'raw';out=root/'standard_results'
    if not (out/'protocol.json').exists():
        invoke('standard/read_base.py',archive,cache,out)
        invoke('standard/split_data.py',test,cache,prep,out)
        invoke('standard/registry.py','freeze',out)
    for name in ('kws12','words35'):
        if not (out/(name+'_seal.json')).exists():
            invoke('standard/train_std.py',prep,root/'models',out,*(name+':'+k for k in ('old','delta','pool','dscnn')))
            invoke('standard/registry.py','seal',out,name)
        if not (out/(name+'_scored.json')).exists():
            invoke('verify_standard.py','score',prep,out,name)
    invoke('verify_standard.py','summarize',out)
    invoke('verify_standard.py','verify',out)
if __name__=='__main__':run(*(Path(t).resolve() for t in sys.argv[1:4]))
