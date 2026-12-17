"""Extract new Xiao examples from the transcribed, hand-indexed subset.
Run with Python 3.10+ in this directory. No historic group or prediction columns are consumed.
"""

import collections
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
ARCHIVE = HERE.parent / "archive.csv"
GLYPH_LINKS = ROOT / "reports/slip_study/glyph_links.csv"
old = ROOT / "reports/scribe_evidence/weak_labels.csv"
URL = "https://jas.hkbu.edu.hk/content/ito/en/_jcr_content.ssocheck.json?pathPdf=%2Fcontent%2Fdam%2Fjas-assets%2Fpublications%2Fbulletin-of-the-jao-tsung-i-academy-of-sinology%2Fissue-11%2Fi11_03.pdf"


def read(fname):
    with fname.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def write(fname, rows):
    with (HERE / fname).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def build():
    oldids = {r["image_id"] for r in read(old)}
    titles = dict(
        zip(
            "至誥夜金琴芮赤上中下壽丘啻皇越",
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
                "湯處於湯丘",
                "湯在啻門",
                "皇門",
                "越公其事",
            ],
            strict=True,
        )
    )
    # Only the specific cited title groups on pp. 80 and 89 of Xiao 2024.
    hand = {x: "A" for x in "至誥夜金琴芮赤上中下壽"}
    hand.update({"丘": "B", "啻": "B", "皇": "C", "越": "C"})
    pool = {}
    codes = {}
    for r in read(GLYPH_LINKS):
        pool[r["image_id"]] = (r["title"], int(r["num"]), r["glyph"].split("（")[0].rstrip("="))
        codes[r["title"]] = r["article"]
    allids = collections.defaultdict(list)
    for row in read(ARCHIVE):
        uid, glyph = row["image_id"], row["glyph"]
        code, num, _ = uid.split("-")
        allids[code, int(num), glyph.split("（")[0].rstrip("=")].append(uid)
    rows = []
    seen = set(oldids)
    for raw in (HERE / "transcription.txt").read_text(encoding="utf-8-sig").splitlines():
        page, where, glyph, *refs = raw.split()
        counts = collections.Counter((r[0], int(n)) for r in refs for n in r[1:].split(","))
        for (ab, num), n in counts.items():
            title = titles[ab]
            s = hand[ab]
            candidates = allids[codes[title], num, glyph]
            uid = candidates[0] if len(candidates) == 1 else ""
            status = "usable"
            if len(candidates) != 1 or n != 1:
                status = "ambiguous" if candidates else "no_glyph"
            elif uid not in pool:
                status = "outside_pool"
            elif uid in seen:
                status = "old" if uid in oldids else "repeated"
            else:
                assert pool[uid] == (title, num, glyph)
            if s == "A":
                if where == "表5":
                    source = "A–A组标准形（书手A）"
                else:
                    source = (
                        "书手A（第80页注7，按篇目关联）"
                        if where == "表2"
                        else "正文对比书手A十一篇的异形字（第80页注7）"
                    )
            else:
                source = f"第89页注12转引李美辰书手{s}，按篇目关联"
            rec = {
                "image_id": uid,
                "source_group": f"xiao2024:{s}",
                "printed": glyph,
                "locator": f"{where} p.{page} {glyph}《{title}》简{num}",
                "method": f"{source}，原库同简基础字唯一",
                "url": URL + "#page=" + str(int(page) - 76),
                "grade": "direct" if s == "A" and where != "表2" else "indirect",
            }
            rows.append(dict(**rec, status=status, n_source=n, ids="|".join(candidates)))
            if status == "usable":
                seen.add(uid)
    write("audit.csv", rows)
    keep = [
        {k: r[k] for k in ("image_id", "source_group", "printed", "locator", "method", "url", "grade")}
        for r in rows
        if r["status"] == "usable"
    ]
    write("added.csv", keep)
    print("Original examples:", sum(r["n_source"] for r in rows), "distinct references:", len(rows))
    print("Status:", collections.Counter(r["status"] for r in rows))
    print(
        "New assignments:",
        len(keep),
        collections.Counter(r["source_group"] for r in keep),
        collections.Counter(r["grade"] for r in keep),
    )
    print("New image-id coverage:", len({r["image_id"].rsplit("-", 1)[0] for r in keep}), "slips")

    # Footnote 27 locates four phrases, but gives no manuscript slip IDs.
    # Keep IDs inferred from contiguous glyph sequences OUT of added.csv.
    by_title = collections.defaultdict(dict)
    for (code, num, base), ids in allids.items():
        for uid in ids:
            by_title[code][num, int(uid.split("-")[-1])] = (base, uid)
    context = []
    for ab, phrase, offset in [
        ("至", "亓女怠", 1),
        ("琴", "良惪亓女怠", 3),
        ("芮", "可亓女怠", 2),
        ("赤", "朕疾女可", 2),
    ]:
        code = codes[titles[ab]]
        ordered = by_title[code]
        hits = []
        for n, i in ordered:
            ref = [ordered.get((n, i + j), ("", "")) for j in range(len(phrase))]
            if "".join(a for a, b in ref) == phrase:
                hits.append(ref)
        assert len(hits) == 1
        for base, uid in hits[0][offset:]:
            if uid in seen or uid not in pool:
                continue
            assert pool[uid][2] == base
            context.append(
                {
                    "image_id": uid,
                    "source_group": "xiao2024:A",
                    "printed": base,
                    "locator": f"p.102 表9下正文及注27《{titles[ab]}》“{phrase[offset:]}”",
                    "method": f"注27引文上下文与全库连续字序唯一匹配（{phrase}）。原文未印简号，按数据库转写，非独立简级证据",
                    "url": URL + "#page=26",
                    "grade": "indirect",
                }
            )
    write("context.csv", context)
    print("Separate context-only candidates:", len(context))


if __name__ == "__main__":
    build()
