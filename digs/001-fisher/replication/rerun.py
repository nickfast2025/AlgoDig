"""Run the locked comparisons on original archives. Outputs stay in a separate directory.
See README.md for download links, exploratory-stage commands and scope.
"""
import argparse,sys,os,subprocess,json
from pathlib import Path
HERE=Path(__file__).resolve().parent

def invoke(script,*args):
    cmd=[sys.executable,'-u',str(HERE/script),*map(str,args)]
    print('+',*cmd,flush=True)
    subprocess.run(cmd,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),check=True)
def core(b,primary):
    for arm,lo in [('transfer',1),('small',13),('main',25)]:
        invoke('blind/networks.py',b,'train',arm)
        invoke('blind/networks.py',b,'predict',arm,'--lo',lo,'--hi',60)
        invoke('blind/old.py',b,arm,'--lo',lo,'--hi',60)
        for start,end in [(1,12),(13,24),(25,60)]:
            if start>=lo:invoke('blind/scoring.py',b,primary,'lock',arm,start,end)
def score_core(b,primary):
    for arm,lo in [('transfer',1),('small',13),('main',25)]:
        for start,end in [(1,12),(13,24),(25,60)]:
            if start>=lo:
                invoke('blind/scoring.py',b,primary,'score',arm,start,end)
                if end<=24:invoke('blind/metrics.py',primary,arm,start,end)
    invoke('blind/metrics.py',primary,'all',60)
    invoke('blind/diagnose.py',b,primary)
def supplements(base,extra,fisher,raw):
    for tag in ['arabic','mini','main','transfer']:
        if tag in ('arabic','mini'):
            invoke('extension/prepare_other.py',tag,raw/('commands.zip' if tag=='mini' else 'spokenArabic.zip'),base)
        for action in ('classic','train','predict'):invoke('extension/experiment.py',base,tag,action)
        invoke('extension/seal.py','seal',tag,base,extra)
        invoke('fisher/recipe.py',base,tag,fisher)
    invoke('extension/condition_input.py',base,raw/'audio.zip')
    for action in ('classic','nets'):invoke('extension/conditions.py',base,action)
    invoke('extension/seal.py','seal','corrupt',base,extra)
def score_supplements(base,extra,primary):
    for tag in ['main','transfer','mini','arabic','corrupt']:
        invoke('extension/seal.py','score',tag,base,extra,primary)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('sources',type=Path,help='Folder with fsdd.zip, audio.zip, spokenArabic.zip and commands.zip')
    p.add_argument('destination',type=Path,help='New folder for the rerun')
    p.add_argument('--repo',type=Path,help='Optional checkout of AudioMNIST for raw Git object verification')
    p.add_argument('--stage',choices=['all','prepare','core','supplements','score'],default='all')
    a=p.parse_args()
    raw=a.sources.resolve();base=a.destination.resolve()
    if base==HERE or base in HERE.parents:raise ValueError('Choose a separate directory')
    if a.stage in ('all','prepare') and base.exists() and any(base.iterdir()):raise ValueError('Choose an empty working directory')
    primary=base/'locked_results';extra=base/'extra_results';fisher=base/'fisher_results';b=base/'blind'
    if a.stage in ('all','prepare'):
        for n in ('fsdd.zip','audio.zip','spokenArabic.zip','commands.zip'):
            if not (raw/n).is_file():raise FileNotFoundError(raw/n)
        invoke('blind/packet_fix.py',raw/'fsdd.zip',raw/'audio.zip',b)
        invoke('blind/audit_source.py',b,primary/'sources.json',raw/'fsdd.zip',raw/'audio.zip','--waves',
               *(['--repo',a.repo] if a.repo else []))
        doc=json.loads((primary/'sources.json').read_text());ref=json.loads((HERE/'locked_results'/'sources.json').read_text())
        for k in ('audio_path_oid_fingerprint','id_pcm_fingerprint','duplicates'):
            if doc[k]!=ref[k]:raise ValueError('Data identity mismatch: '+k)
    if a.stage in ('all','core'):core(b,primary)
    if a.stage in ('all','supplements'):supplements(base,extra,fisher,raw)
    if a.stage in ('all','score'):
        score_core(b,primary)
        score_supplements(base,extra,primary)
        invoke('report.py',base)
if __name__=='__main__':main()
