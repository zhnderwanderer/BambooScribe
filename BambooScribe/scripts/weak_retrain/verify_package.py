"""Validate the packaged SHA-256 inventory and the eight upstream bundle files."""
from pathlib import Path
from hashlib import file_digest
import json,sys
ROOT=Path(__file__).resolve().parent
def digest(p):
    with p.open('rb') as f:return file_digest(f,'sha256').hexdigest()
def check():
    hashes=ROOT/'SHA256SUMS.txt'
    if hashes.exists():
        lines=hashes.read_text(encoding='utf8').splitlines()
        for row in lines:
            expected,name=row.split('  ',1)
            file=(ROOT/name).resolve()
            if ROOT not in file.parents or digest(file)!=expected:raise ValueError('File mismatch: '+name)
        print(len(lines),'archive files checked')
    elif '--bundle-only' not in sys.argv:raise FileNotFoundError('Run in the extracted archive or use --bundle-only')
    data=json.loads((ROOT/'gpu4060/checksums.json').read_text(encoding='utf8'))
    assert len(data)==8
    for name,expected in data.items():
        if digest(ROOT/'assets/bundle'/name)!=expected:raise ValueError(name)
    print('Verified all eight upstream files')
if __name__=='__main__':check()
