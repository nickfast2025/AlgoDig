"""Download the prespecified 22 split files and eligible audio archives, rerun, seal and score."""
from rerun import *
def run(root):
    assert root!=HERE and HERE not in root.parents and root not in HERE.parents
    root.mkdir(exist_ok=True,parents=True)
    base=root/'mlcommons';out=root/'many_results'
    if not (out/'seal.json').exists():
        invoke('many/acquire.py',base,'splits')
        invoke('many/inventory.py',base,base/'metadata')
        accepted=json.loads((base/'metadata/ready.json').read_text())
        assert accepted
        invoke('many/acquire.py',base,'audio',*accepted)
        invoke('many/sound_input.py',base,out)
        invoke('many/train_many.py',base/'prepared',base/'cache',out)
        invoke('verify_many.py','seal',out)
    if not (out/'scored.json').exists():invoke('verify_many.py','score',base/'prepared',out)
    invoke('verify_many.py','verify',out)
if __name__=='__main__':run(Path(sys.argv[1]).resolve())
