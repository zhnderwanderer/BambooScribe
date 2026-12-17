"""Materialize a clean experiment from the pinned Git tree, weak labels and official release."""
from pathlib import Path
import argparse,hashlib,json,subprocess,zipfile

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
COMMIT='85ec07059a6953d50489d561a9f388fc26faa26b'
ZIP_SHA='ae57008427c4e3ea4f7e78165a74c38fc6af0f05a2ee318afa0f47235ddd0b1f'
def canonical(raw,mode):
    if mode=='raw':return raw
    text=raw.replace(b'\r\n',b'\n')
    if mode=='lf_tail':return text[:-1]+b'\r\n'
    return text if mode=='lf' else text.replace(b'\n',b'\r\n')
def base_data(key,src,pack):
    if key=='archive':return pack.read(src)
    if key=='source':return (HERE/src).read_bytes()
    if key=='labels':return (PROJECT/src).read_bytes()
    local=PROJECT/src
    if local.exists():return local.read_bytes()
    return git_show(src)
def git_show(src):
    return subprocess.check_output(['git','show',COMMIT+':BambooScribe/'+src],cwd=PROJECT)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--bundle',type=Path,required=True,help='BambooID-4060.zip')
    ap.add_argument('--out',type=Path,required=True,help='New experiment directory')
    args=ap.parse_args()
    if args.out.exists():raise FileExistsError('Choose a new directory for --out')
    with args.bundle.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=ZIP_SHA:raise ValueError('Unexpected release SHA-256')
    spec=json.loads((HERE/'source_files.json').read_text(encoding='utf8'))
    target=args.out.resolve()
    target.mkdir(parents=True,exist_ok=False)
    with zipfile.ZipFile(args.bundle) as release:
        for name,(source,key,mode,expected) in spec.items():
            dest=(target/name).resolve()
            if target not in dest.parents:raise ValueError(name)
            raw=canonical(base_data(source,key,release),mode)
            if hashlib.sha256(raw).hexdigest()!=expected and source=='project':
                raw=canonical(git_show(key),mode)
            if hashlib.sha256(raw).hexdigest()!=expected:raise ValueError('Source mismatch: '+key)
            dest.parent.mkdir(exist_ok=True,parents=True)
            dest.write_bytes(raw)
    print(len(spec),'files ready at',target)
if __name__=='__main__':main()
