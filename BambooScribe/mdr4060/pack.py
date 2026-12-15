"""Build with python -m mdr4060.pack <CHUBS-15k-v1-bundle-directory>."""
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def build(folder):
    dest = ROOT / 'artifacts/BambooID-MDR.zip'
    dest.parent.mkdir(exist_ok=True)
    lock = json.loads((HERE / 'checksums.json').read_text())
    source = json.loads((ROOT / 'gpu4060/checksums.json').read_text())
    for name, expected in lock.items():
        if expected != source[name] or digest(folder / name) != expected:
            raise ValueError('Data differs from v1: ' + name)
    with ZipFile(dest, 'w', compression=ZIP_DEFLATED) as archive:
        for name in lock:
            archive.write(folder / name, 'bundle/' + name,
                          compress_type=ZIP_STORED if name.endswith('.zip') else ZIP_DEFLATED)
        for name in ['run.py', 'data.py', 'network.py', 'requirements-win.txt', 'checksums.json', 'start.ps1']:
            archive.write(HERE / name, 'mdr4060/' + name)
        for name in ['__init__.py', 'model.py', 'metric_learning.py']:
            archive.write(ROOT / 'bambooscribe' / name, 'bambooscribe/' + name)
        for name in ['README.md', 'NOTICE.txt']:
            archive.write(HERE / name, name)
        archive.write(ROOT / 'gpu4060/LICENSE-CHUBS.txt', 'LICENSE-CHUBS.txt')
        for name in ['run.bat', 'long-K200.bat']:
            archive.writestr(name, (HERE / name).read_text().replace('\n', '\r\n'))
    checksum = digest(dest)
    dest.with_suffix('.zip.sha256').write_text(checksum + '  ' + dest.name + '\n')
    print(dest, dest.stat().st_size, checksum)


if __name__ == '__main__':
    build(Path(sys.argv[1]))
