from pathlib import Path
import sys,os,subprocess,zipfile,tempfile,hashlib,json
from html.parser import HTMLParser
from verify_package import digest
root=Path(__file__).resolve().parent
dest=Path(tempfile.mkdtemp(prefix='checked-',dir=root/'checks'))
print(dest,flush=True)
source=root/'deliverables'
for line in (source/'SHA256SUMS.txt').read_text().splitlines():
    expect,name=line.split('  ')
    assert digest(source/name)==expect
with zipfile.ZipFile(source/'BambooScribe-retrain.zip') as z:
    assert all((dest/p).resolve().is_relative_to(dest) for p in z.namelist())
    z.extractall(dest)
for command in ('verify_package.py','verify_arc.py --scores-only','evaluate_all.py --tables-only','extra_report.py'):
    print('Checking',command,flush=True)
    subprocess.run([sys.executable,'-B','-X','utf8',*command.split()],cwd=dest,check=True)
for f in ['index.html','scores.csv','comparison.csv','averages.csv','cross_scores.csv','parallel.csv','wang_seeds.csv','feature_overlap.csv','paired_deltas.csv']:
    assert digest(source/f)==digest(dest/'deliverables'/f),f
class Check(HTMLParser):
    def __init__(self):super().__init__();self.links=[];self.states=set()
    def handle_starttag(self,tag,attrs):
        attr=dict(attrs)
        if 'href' in attr:self.links.append(attr['href'])
        if 'data-view' in attr:self.states.add(attr['data-view'])
page=Check()
page.feed((source/'index.html').read_text(encoding='utf8'))
assert len(page.states)==20
for link in page.links:
    assert (dest/'deliverables'/link).exists(),link
with zipfile.ZipFile(source/'BambooScribe-results.zip') as z:
    assert all('deliverables/'+s in z.namelist() for s in page.links)
print('OK SHA256, model replay, CSV, 20 report views, links and both ZIPs',flush=True)
