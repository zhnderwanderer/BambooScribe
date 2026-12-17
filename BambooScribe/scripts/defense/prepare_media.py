"""Get the original eight illustrations from the project and its published deck."""
import argparse
from pathlib import Path
from zipfile import ZipFile

parser = argparse.ArgumentParser()
parser.add_argument("--reports", type=Path, default=Path(__file__).resolve().parents[2] / "reports")
reports = parser.parse_args().reports
dest = Path("media")
dest.mkdir(exist_ok=True)
for stem in ("A", "B", "C", "tian", "huo"):
    filename = stem + ".jpg"
    (dest / filename).write_bytes((reports / "research_overview" / "story" / filename).read_bytes())

with ZipFile(reports / "基于度量学习的清华简书手鉴别_答辩.pptx") as deck:
    for name, part in {'wangA.png': 'ppt/media/image.png', 'wangB.png': 'ppt/media/image2.png', 'plate3.jpg': 'ppt/media/image.jpeg'}.items():
        (dest / name).write_bytes(deck.read(part))
