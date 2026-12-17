"""Rebuild the source-location index from the manually transcribed Table 1, Xiao 2024.
Run: python scripts/xiao_match.py data/scribe_evidence/xiao_index.txt reports/slip_study/glyph_links.csv data/scribe_evidence/xiao_examples.csv
No labels or model scores are inputs. No output is a hard scribe label.
"""

import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

TITLES = dict(
    zip(
        "至誥夜金琴芮赤上中下壽祭",
        [
            "尹至",
            "尹誥",
            "耆夜",
            "金縢",
            "周公之琴舞",
            "芮良夫毖",
            "赤鵠之集湯之屋",
            "說命上",
            "說命中",
            "說命下",
            "殷高宗問於三壽",
            "祭公",
        ],
    )
)
# Alternative transcriptions require image verification and are never strict matches.
ALIASES = {"答": {"會[合]"}, "䎽": {"{尒䎽}"}, "若": {"{艹若}"}, "敢": {"{厂敢}"}}
URL = "https://jas.hkbu.edu.hk/content/ito/en/_jcr_content.ssocheck.json?pathPdf=%2Fcontent%2Fdam%2Fjas-assets%2Fpublications%2Fbulletin-of-the-jao-tsung-i-academy-of-sinology%2Fissue-11%2Fi11_03.pdf"

# Table 1 labels five illustrations with a repetition mark (重).
REPEATED = {(83, "民", 6), (84, "敬", 6), (85, "我", 10), (86, "夏", 5), (86, "夏", 13)}


def build(index_path, images_path):
    by_slip = defaultdict(list)
    with Path(images_path).open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            by_slip[r["title"], int(r["num"])].append((r["slip_id"], r["image_id"], r["glyph"]))
    examples = []
    for line in Path(index_path).read_text(encoding="utf-8-sig").splitlines():
        page, glyph, *refs = line.split()
        ordinal = 0
        for ref in refs:
            for raw_num in ref[1:].split(","):
                ordinal += 1
                title = TITLES[ref[0]]
                num = int(raw_num.rstrip("背"))
                side = "背" if raw_num.endswith("背") else "正"
                examples.append((int(page), glyph, ordinal, title, num, side))
    assert Counter(e[0] for e in examples) == {83: 91, 84: 143, 85: 120, 86: 94, 87: 69}
    counts = Counter((title, num, side, g) for _, g, _, title, num, side in examples)
    for page, g, order, title, num, side in examples:
        rows = by_slip[title, num]
        n = counts[title, num, side, g]
        matches = []
        if not rows:
            status = "no_slip"
        elif side == "背":
            status = "verso"
        else:
            matches = [r for r in rows if r[2].split("（")[0].rstrip("=") == g]
            if matches:
                if n == len(matches) == 1:
                    status = "unique"
                elif n == len(matches):
                    status = "set_only"
                else:
                    status = "count_mismatch"
            else:
                matches = [r for r in rows if f"（{g}）" in r[2] or r[2] in ALIASES.get(g, set())]
                status = "variant_review" if matches else "unresolved"
        yield {
            "source": "xiao2024",
            "url": URL + f"#page={page - 76}",
            "source_hand": "xiao2024:A",
            "page": page,
            "table": "1",
            "printed_glyph": g,
            "ordinal": order,
            "title": title,
            "num": num,
            "side": side,
            "repeat_mark": (page, g, order) in REPEATED,
            "source_count": n,
            "slip_id": rows[0][0] if rows and side == "正" else "",
            "status": status,
            "image_id": matches[0][1] if status == "unique" else "",
            "candidate_ids": "|".join(r[1] for r in matches),
            "candidate_glyphs": "|".join(r[2] for r in matches),
        }


if __name__ == "__main__":
    source, images, target = sys.argv[1:]
    records = list(build(source, images))
    with Path(target).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    print("status", Counter(r["status"] for r in records))
    print("unique IDs", len({r["image_id"] for r in records if r["image_id"]}))
    print("unique slips", len({r["slip_id"] for r in records if r["image_id"]}))
    print(
        "unique+set IDs",
        len(
            {
                i
                for r in records
                if r["status"] in ("unique", "set_only")
                for i in r["candidate_ids"].split("|")
            }
        ),
    )
    print("total mapped slips", len({r["slip_id"] for r in records if r["slip_id"]}))
