"""Rebuild Lai (2023) examples from hand-entered positive list and the full CHUBS manifest."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
ARCHIVE = HERE.parent / "archive.csv"
GLYPH_LINKS = ROOT / "reports/slip_study/glyph_links.csv"
table = (HERE / "transcription.txt").read_text(encoding="utf-8-sig")
arts = dict(
    zip(
        "至誥夜金琴芮赤上中下壽祭",
        ["01A", "01B", "01E", "01F", "03D", "03E", "03H", "03A", "03B", "03C", "05F", "01H"],
    )
)
pool = defaultdict(list)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


ids = {r["image_id"]: r for r in rows(GLYPH_LINKS)}
old = {r["image_id"] for r in rows(ROOT / "reports/scribe_evidence/weak_labels.csv")}
for item in rows(ARCHIVE):
    uid, glyph = item["image_id"], item["glyph"]
    article, num, _ = uid.split("-")
    pool[article, int(num)].append((uid, glyph))


def items():
    for line in table.splitlines():
        pg, section, gly, *groups = line.split()
        j = 0
        for group in groups:
            a = arts[group[0]]
            for n in group[1:].split(","):
                j += 1
                yield (int(pg), section, gly, a, int(n), j)


src = next(
    x
    for x in map(
        json.loads,
        (ROOT / "data/scribe_evidence/sources.jsonl").read_text(encoding="utf-8-sig").splitlines(),
    )
    if x["id"] == "cr_lai"
)


def unique_match(gly, a, n):
    alias = {
        "乍": ["拃（作）", "拃"],
        "越": ["{戉阝}"],
        "風旁": ["{風孚}"],
        "陟": ["劯"],
        "築": ["{竹土}"],
    }
    options = []
    for i, x in pool[a, n]:
        if x.split("（")[0].rstrip("=") == gly:
            options.append((i, x, "direct", "原库同简释字唯一，未核字图"))
        elif "（" + gly + "）" in x:
            options.append((i, x, "indirect", f"原库同简括注{x}唯一，释读待核图"))
        elif x in alias.get(gly, []):
            options.append((i, x, "indirect", f"原库同简异释或部件{x}候选，需核图"))
    return options


def output(path, records, cols):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols.split(","))
        w.writeheader()
        w.writerows(records)


def build():
    add = []
    audit = []
    assert len(ids) == 15000 and len(old) == 450
    assert len({i for rows_ in pool.values() for i, x in rows_}) == sum(map(len, pool.values()))
    assert {
        i for i in ids if i not in {j for j, v in pool[ids[i]["article"], int(ids[i]["num"])]}
    } == set()
    hit = set(old)
    for pg, section, gly, a, n, j in items():
        opts = unique_match(gly, a, n)
        locator = f"p.{pg} {section} {gly} {a}简{n}"
        url = src["url"] + f"#page={pg - 106}"
        result = "缺字或号异" if not opts else "同简多例"
        if len(opts) == 1:
            i, x, grade, method = opts[0]
            result = "集外" if i not in ids else "已有" if i in hit else "新增"
            if result == "新增":
                assert ids[i]["glyph"] == x and ids[i]["article"] == a and int(ids[i]["num"]) == n
                add.append(
                    {
                        "image_id": i,
                        "source_group": "lai2023:尹至",
                        "printed": gly,
                        "locator": locator,
                        "method": method,
                        "url": url,
                        "grade": grade,
                    }
                )
                hit.add(i)
        audit.append(
            {
                "locator": locator,
                "url": url,
                "page_row_number": j,
                "result": result,
                "candidates": "|".join(i for i, *_ in opts),
            }
        )
    # The article mentions two 力 in slip 16. The quotations distinguish them
    # despite an apparent 誤植 in the printed title (or PDF text layer). No other
    # ambiguous same-slip examples are treated as quotation-resolved here.
    textseq = sorted(pool["05F", 16])
    for context in ("不力", "同民之力"):
        matches = [
            textseq[k + len(context) - 1][0]
            for k in range(len(textseq) - len(context) + 1)
            if "".join(x for i, x in textseq[k : k + len(context)]) == context
        ]
        assert len(matches) == 1
        i = matches[0]
        assert i in ids and i not in hit and ids[i]["glyph"] == "力"
        row = {
            "image_id": i,
            "source_group": "lai2023:尹至",
            "printed": "力",
            "locator": f"p.119 三（二）1（1）力 05F简16「{context}」",
            "method": "同简两处，连续引文唯一。PDF文本题名作鄭壽，据上下文暂对三壽，待核",
            "url": src["url"] + "#page=13",
            "grade": "indirect",
        }
        add.append(row)
        hit.add(i)
        audit.append(
            {
                "locator": row["locator"],
                "url": row["url"],
                "page_row_number": "",
                "result": "新增",
                "candidates": i,
            }
        )
    # No number printed for 白 in 尹誥. The source names this specific word,
    # and only one 白 occurs across the full CHUBS transcription of the work.
    only_white = [
        i for (a, n), ls in pool.items() if a == "01B" for i, x in ls if x.split("（")[0] == "白"
    ]
    assert only_white == ["01B-04-13"] and only_white[0] in ids and only_white[0] not in hit
    row = {
        "image_id": only_white[0],
        "source_group": "lai2023:尹至",
        "printed": "白",
        "locator": "p.119 三（二）1（2）亳 尹誥（原文未标简号）",
        "method": "原文点名尹誥的白读亳，按整篇原库唯一白暂对01B简4，待核",
        "url": src["url"] + "#page=13",
        "grade": "indirect",
    }
    add.append(row)
    hit.add(row["image_id"])
    audit.append(
        {
            "locator": row["locator"],
            "url": row["url"],
            "page_row_number": "",
            "result": "新增",
            "candidates": row["image_id"],
        }
    )
    output(HERE / "added.csv", add, "image_id,source_group,printed,locator,method,url,grade")
    output(HERE / "audit.csv", audit, "locator,url,page_row_number,result,candidates")
    print(len(add), Counter(r["grade"] for r in add), Counter(r["result"] for r in audit))


if __name__ == "__main__":
    build()
