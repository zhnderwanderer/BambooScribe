"""Extract and cross-reference Shi Zhenying's Qinghua 7 examples.

python extract_shi.py --glyphs reports/slip_study/glyph_links.csv --out shi_examples.csv
Use --html path/to/a/saved/page.html to run offline. Requires Python 3.10+.
The resulting coordinates are illustrations, never reviewed handwriting labels.
"""

import argparse
import csv
import re
from collections import Counter, defaultdict
from html.parser import HTMLParser
from pathlib import Path
from urllib.request import urlopen

URL = "https://m.bsm.org.cn/?chujian/7899.html="
TITLES = {"子犯子餘": "07A", "晉文公入於晉": "07B", "趙簡子": "07C", "越公其事": "07D"}
# Shi's dimensions table gives the usual characters per line, not hard limits.
# Reject grossly malformed numbers but do not attempt to correct them.
COORD = re.compile(r"(" + "|".join(TITLES) + r")(第[一二三四五六七八九十]+章)?\s*(\d+)\s*[-–]\s*(\d+)")
# Each token is an article section header, not a transcription of arbitrary examples.
HEADINGS = {
    "(1)或": "或",
    "(2)孤": "孤",
    "(3)構件“老”": "构件老",
    "(4)起": "起",
    "(1)構件“勿”": "构件勿",
    "(2)而": "而",
    "(1)構件“止”": "构件止",
    "(2)構件“巳”": "构件巳",
    "(1)為": "為",
    "(1)天": "天",
    "從縱向主筆的起筆看": "纵向主笔",
    "1.不": "不",
    "1.構件“": "特征构件一",
    "2.構件“皿”": "构件皿",
    "3.凥": "凥",
    "4.庶": "庶",
    "1.是": "是",
    "4.構件“又”": "政",
    "在兩個字迹單位中各出現一次的字符比較表": "单次字比较表",
}
TOKEN = re.compile("|".join(map(re.escape, HEADINGS)))
# Only whole-character headings with an unambiguous literal match, not components.
SIMPLE = set("或孤起而為天不凥庶是政")
NORMALIZE = str.maketrans({"爲": "為"})


class Examples(HTMLParser):
    """Emit only coordinates adjacent to their source illustration."""

    def __init__(self):
        super().__init__()
        self.section = "编号说明"
        self.previous = ""
        self.rows = []
        self.headings = []

    def handle_starttag(self, tag, attrs):
        if tag == "img":
            self.previous = dict(attrs).get("src", "").split("/")[-1]

    def handle_data(self, text):
        text = text.strip()
        if not text:
            return
        for m in TOKEN.finditer(text):
            self.section = HEADINGS[m[0]]
            if not self.headings or self.headings[-1] != m[0]:
                self.headings.append(m[0])
        for m in COORD.finditer(text):
            if not self.previous:
                raise ValueError(f"Missing illustration for {m[0]}")
            self.rows.append((m[1], int(m[3]), int(m[4]), m[0], self.section, self.previous))
        self.previous = ""


def extract(html):
    parser = Examples()
    parser.feed(html)
    parser.close()
    if parser.headings != list(HEADINGS):
        raise ValueError(f"Article structure changed. Inspect heading sequence: {parser.headings}")
    rows = defaultdict(list)
    for title, slip, position, raw, section, pic in parser.rows:
        rows[(title, slip, position)].append((raw, section, pic))
    if not rows:
        raise ValueError("No article coordinates found")
    return rows


def match(examples, glyphs):
    index = {}
    with glyphs.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            title = row["title"]
            if title not in TITLES:
                continue
            prefix, slip, pos = row["image_id"].split("-")
            key = title, int(slip), int(pos)
            if (
                prefix != TITLES[title]
                or row["article"] != prefix
                or int(slip) != int(row["num"])
                or key in index
            ):
                raise ValueError(f"Ambiguous or inconsistent coordinate {key}")
            index[key] = row["image_id"], row["glyph"]
    for key, refs in examples.items():
        title, slip, position = key
        raw, sections, images = (list(dict.fromkeys(column)) for column in zip(*refs))
        image_id, glyph = index.get(key, ("", ""))
        literals = set(sections).intersection(SIMPLE)
        if position > 99 or position == 0:
            status = "原文编号异常"
        elif not image_id:
            status = "15k无该坐标"
        elif not literals:
            status = "仅坐标命中"
        elif literals == {glyph.translate(NORMALIZE)}:
            status = "坐标与释字吻合"
        else:
            status = "坐标命中但释字待核"
        yield {
            "source_url": URL,
            "original_ref": "|".join(raw),
            "title": title,
            "slip": slip,
            "position": position,
            "mentions": len(refs),
            "section": "|".join(sections),
            "illustration": "|".join(images),
            "image_id": image_id,
            "glyph": glyph,
            "status": status,
        }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--html", type=Path, help="Local UTF-8 HTML instead of downloading")
    ap.add_argument("--glyphs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.html:
        html = args.html.read_text(encoding="utf-8-sig")
    else:
        with urlopen(URL, timeout=30) as response:
            html = response.read().decode("utf-8-sig")
    rows = list(match(extract(html), args.glyphs))
    with args.out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("mentions:", sum(r["mentions"] for r in rows), "unique:", len(rows))
    print(Counter(r["status"] for r in rows))
    for title in TITLES:
        matches = [r for r in rows if r["title"] == title and r["image_id"]]
        print(title, "coordinates:", len(matches), "slips:", len({r["slip"] for r in matches}))


if __name__ == "__main__":
    main()
