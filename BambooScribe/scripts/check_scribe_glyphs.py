"""Check the example index against CHUBS glyphs.zip, without extracting the images.

Accepts either the full archive or just its original central directory and end records.
"""

import argparse
import json
import re
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

BASE = Path(__file__).resolve().parents[1] / "data/scribe_evidence"


def rows(name):
    return [json.loads(s) for s in (BASE / name).read_text(encoding="utf8").splitlines()]


def audit(archive):
    matches = defaultdict(list)
    with ZipFile(archive) as z:
        for name in z.namelist():
            m = re.fullmatch(r"glyphs/([^/]+)/清華簡_.*_((\d\d[A-Z])-(\d+)-\d+)\.png", name)
            if not m:
                continue
            glyph, uid, code, num = m.groups()
            matches[code, int(num), glyph.split("（")[0].rstrip("=")].append(uid)
        for r in rows("full_index_check.jsonl"):
            uid = r["image_id"]
            code, num, _ = uid.split("-")
            if matches[code, int(num), r["glyph"]] != [uid]:
                raise ValueError("Not unique in the full index: " + uid)
        for r in rows("local_check.jsonl"):
            info = z.getinfo(r["path"])
            if info.header_offset >= 0 and sha256(z.read(info)).hexdigest() != r["sha256"]:
                raise ValueError(r["image_id"])
    print("Full index matches:", len(rows("full_index_check.jsonl")))
    print(
        "Verified local positions:",
        len(rows("local_check.jsonl")),
        "(directory only)" if info.header_offset < 0 else "(SHA-256 checked)",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    audit(cli.parse_args().archive)
