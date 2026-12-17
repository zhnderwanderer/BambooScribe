"""Search packet for the literature agent. No predictions or old groups in the packet."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GLYPHS = ROOT / "reports/slip_study/glyph_links.csv"
INPUT = ROOT / "data/scribe_evidence"
FIELDS = ("article", "title", "num", "slip_id", "image_id", "glyph")
SIMPLE = str.maketrans(
    "誥訓縢門說書樂辭鵠湯處於殷壽鄭規問儀產餘晉趙簡氣屬虞華寫補異跡與錄兩誰許別卦為筆後",
    "诰训縢门说书乐辞鹄汤处于殷寿郑规问仪产余晋赵简气属虞华写补异迹与录两谁许别卦为笔后",
)
ALT = {
    "01F": ["周武王有疾周公所自以代王之志", "金滕"],
    "03A": ["說命", "傅說之命上", "説命上"],
    "03B": ["說命", "傅說之命中", "説命中"],
    "03C": ["說命", "傅說之命下", "説命下"],
    "03H": ["赤鳩之集湯之屋", "赤鵠"],
    "05B": ["封許之命"],
    "05E": ["湯在帝門", "啻門"],
    "05F": ["三壽"],
    "06C": ["鄭文公問太伯", "鄭文公問太伯甲本"],
    "06D": ["鄭文公問太伯", "鄭文公問太伯乙本"],
    "07A": ["子犯子余"],
    "08G": ["八氣五味"],
}
TERMS = re.compile(
    r"书手|抄手|写手|字迹|笔迹|合抄|同手|异手|一人|两人|同一人|同一.{0,12}抄写|书写者|"
    r"校改|校补|补写|改正字形|补入|加写|写錯|写错|补字|改写|重写|书写习惯|分工抄写|补笔"
)
SPOT = re.compile(
    r"(?:第?[〇零一二三四五六七八九十百\d]+简|简[〇零一二三四五六七八九十百\d]+|校补|补写|改正字形|加写|校改|写错|笔誤|写錯|校補)"
)


def norm(text):
    return (
        re.sub(r"\s+", "", unicodedata.normalize("NFKC", text).translate(SIMPLE))
        .replace("説", "说")
        .replace("爲", "为")
    )


def read_manifest(path=GLYPHS):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return [{k: row[k] for k in FIELDS} for row in csv.DictReader(f)]


def aliases(rows):
    return {
        r["article"]: list(dict.fromkeys([r["title"], norm(r["title"]), *ALT.get(r["article"], [])]))
        for r in rows
    }


def search(pages, names, radius=190):
    """Return short windows of local context to the agent, never binary labels."""
    terms = {c: {norm(a) for a in forms} for c, forms in names.items()}
    for page, raw in enumerate(pages, 1):
        body = norm(raw)
        last = -radius
        for m in TERMS.finditer(body):
            if m.start() < last + radius // 2:
                continue
            last = m.start()
            clip = body[max(0, last - radius) : m.end() + radius]
            codes = sorted(c for c, words in terms.items() if any(w in clip for w in words))
            yield {
                "page": page,
                "offset": last,
                "articles": codes,
                "term": m.group(),
                "score": 2 * bool(codes)
                + 3 * bool(SPOT.search(clip))
                + min(len(TERMS.findall(clip)), 4),
                "text": clip,
            }


def pages(path):
    if path.suffix.lower() == ".pdf":
        import pymupdf  # optional, local PDF input only

        with pymupdf.open(path) as doc:
            return [p.get_text() for p in doc]
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() in {".htm", ".html"}:
        from bs4 import BeautifulSoup

        text = BeautifulSoup(text, "html.parser").get_text(" ", strip=True)
    return re.split(r"\f|\n---PAGE \d+---\n", text)


def anchor(text):
    # Some local copies are traditional-character mirrors of simplified sources.
    chars = str.maketrans("雖該國魯類辭寫體許門鄭規儀氣", "虽该国鲁类辞写体许门郑规仪气")
    return re.sub(r"[^0-9a-zA-Z一-鿿]", "", norm(text).translate(chars))


def verify(files, out):
    link = json.loads((INPUT / "documents.json").read_text(encoding="utf8"))
    claims = [json.loads(s) for s in (INPUT / "claims.jsonl").read_text(encoding="utf8").splitlines()]
    checks = []
    for path in files:
        if path.name not in link:
            continue
        blocks = [anchor(t) for t in pages(path)]
        for r in claims:
            if r["source"] != link[path.name]:
                continue
            quote = anchor(r["quote"])
            found = [str(i) for i, t in enumerate(blocks, 1) if quote and quote in t]
            checks.append(
                {"id": r["id"], "document": path.name, "pages": " ".join(found), "found": bool(found)}
            )
    (out / "anchor_checks.json").write_text(
        json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print("Anchor checks", len(checks), "unmatched", [r["id"] for r in checks if not r["found"]])


def packet(files, out):
    out.mkdir(exist_ok=True, parents=True)
    rows = read_manifest()
    names = aliases(rows)
    with (out / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    with (out / "queries.jsonl").open("w", encoding="utf8") as f:
        for code, forms in sorted(names.items()):
            for phrase in ("書手 抄手 字跡 同一", "书手 异手 合抄", "簡 校補 補寫 改寫"):
                print(
                    json.dumps(
                        {"code": code, "aliases": forms, "query": f"清華簡 《{forms[0]}》 {phrase}"},
                        ensure_ascii=False,
                    ),
                    file=f,
                )
    hits, logs = [], []
    for path in files:
        blocks = pages(path)
        matches = list(search(blocks, names))
        hits.extend(dict(document=path.name, **row) for row in matches)
        logs.append(
            {
                "document": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "pages": len(blocks),
                "hits": len(matches),
            }
        )
    with (out / "windows.jsonl").open("w", encoding="utf8") as f:
        for row in sorted(hits, key=lambda x: -x["score"]):
            print(json.dumps(row, ensure_ascii=False), file=f)
    (out / "retrieval.json").write_text(json.dumps(logs, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"{len(names)} articles, {len(files)} documents, {len(hits)} windows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "output/scribe_search")
    parser.add_argument("--verify", action="store_true", help="Check quotes only after the search pass")
    args = parser.parse_args()
    packet(args.files, args.out)
    if args.verify:
        verify(args.files, args.out)
