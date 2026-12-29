"""Download only the selected public archives from MLCommons. No person lookup."""
from pathlib import Path
import sys,subprocess,hashlib,tarfile,json,shutil
LANGS='cs uk et tr mn ky ar fy-NL sv-SE mt id el br rm-sursilv ro sl sah lv ia ga-IE zh-CN lt'.split()
assert len(set(LANGS))==22
MIRROR='https://mswc.mlcommons-storage.org/'
def sha(file):
    with file.open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def acquire(place,name,kind):
    assert name in LANGS and kind in ('audio','splits')
    file=place/kind/(name+'.tar.gz')
    file.parent.mkdir(exist_ok=True,parents=True)
    if file.exists():return file
    part=file.with_suffix('.part')
    curl=shutil.which('curl.exe') or shutil.which('curl')
    if not curl:raise FileNotFoundError('Use curl, or download the archives from MLCommons manually.')
    url=MIRROR+kind+'/'+file.name
    for attempt in range(3):
        cmd=[curl,'-fLsS','--connect-timeout','18','--max-time','390','--retry','2','--output',str(part)]
        if attempt==0 and part.exists():cmd.extend(['-C','-'])
        if subprocess.run(cmd+[url]).returncode:continue
        try:
            with tarfile.open(part,'r|gz') as z:
                assert z.next() is not None
        except Exception:continue
        part.replace(file)
        break
    if not file.exists():raise RuntimeError('Unavailable '+url)
    return file
if __name__=='__main__':
    place=Path(sys.argv[1]);kind=sys.argv[2]
    if len(sys.argv)>3:
        langs=sys.argv[3:]
    else:langs=LANGS
    failed=[]
    for name in langs:
        try:
            f=acquire(place,name,kind)
            print(kind,name,f.stat().st_size,sha(f),flush=True)
        except Exception as e:
            failed.append(name)
            print('Failed',name,e,flush=True)
    if failed:raise SystemExit('Failed '+str(failed))
