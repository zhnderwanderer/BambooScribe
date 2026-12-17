"""Replay round 2 of the literature-based Qinghua glyph alignment, offline."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from .scribe_expand_index import render
from .scribe_retrieve import ROOT, read_manifest

DATA = ROOT / "data/scribe_evidence/round2"
REPORT = ROOT / "reports/scribe_evidence/round2"
SOURCE = {
    "xiao2024": "xiao2024",
    "yue_shi2018": "yue_shi2018",
    "lai2023": "cr_lai",
    "li2020b": "cr_li2020b",
}
ALTERNATES = {
    "夏": ["{日止頁}"],
    "答": ["會[合]", "合"],
    "䎽": ["{尒䎽}"],
    "食": ["飤"],
    "敢": ["{厂敢}"],
}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def keyed(rows, field="image_id"):
    index = {r[field]: r for r in rows}
    if len(index) != len(rows) or "" in index:
        raise ValueError(f"Duplicate or missing {field}")
    return index


def table1_inputs():
    """Enumerate all same-slip alternatives before filtering to the 15k subset."""
    archive = keyed(read(DATA / "archive.csv"))
    by_slip = defaultdict(list)
    for uid, row in archive.items():
        art, num, _ = uid.split("-")
        by_slip[f"{art}-{int(num)}"].append((uid, row["glyph"]))
    tab = read(DATA.parent / "xiao_examples.csv")
    groups = defaultdict(list)
    for i, r in enumerate(tab):
        if r["slip_id"]:
            groups[r["slip_id"], r["printed_glyph"]].append(i)
    candidates = {}
    for slip, g in groups:
        candidates[slip, g] = [
            u
            for u, x in by_slip[slip]
            if x.split("（")[0].rstrip("=") == g or f"（{g}）" in x or x in ALTERNATES.get(g, [])
        ]
    return tab, groups, candidates, archive


def table1(pool, old):
    tab, groups, candidates, archive = table1_inputs()
    visual = keyed(read(DATA / "table1/visual.csv"))
    scores = read(DATA / "table1/matches.csv")
    keyed(scores, "seq")
    assigned = keyed(scores)
    assert set(visual) <= set(assigned)
    assert len(scores) == sum(min(len(v), len(candidates[k])) for k, v in groups.items())
    assert len(tab) == 517 and len(assigned) == 509
    output = []
    for uid, s in assigned.items():
        i = int(s["seq"])
        r = tab[i]
        key = r["slip_id"], r["printed_glyph"]
        assert uid in candidates[key] and s["glyph"] == archive[uid]["glyph"]
        assert (s["slip"], s["printed"], s["ordinal"], s["page"]) == (*key, r["ordinal"], r["page"])
        assert (uid in pool) == (s["in15"] == "1")
        if uid not in pool:
            continue
        assert s["glyph"] == pool[uid]["glyph"] and key[0] == pool[uid]["slip_id"]
        prev = old.get(uid)
        grade = "direct"
        how = "图形自动"
        locator = f"表1 p.{r['page']} {key[1]} #{r['ordinal']}"
        if float(s["match"]) >= 0.80 and float(s["margin"]) >= 0.04:
            method = "整字图形匹配，原表无字序"
        elif uid in visual:
            assert visual[uid]["seq"] == s["seq"]
            how = "逐图复核"
            method = "Agent 比对图形，" + visual[uid]["reason"]
        elif prev:
            # Preserve first-round evidence when the new image test is inconclusive.
            assert r["image_id"] == uid and r["status"] == "unique" or uid == "05F-04-21"
            how = "释字定位" if r["status"] == "unique" else "逐图复核"
            method = prev["method"]
        elif len(groups[key]) == len(candidates[key]) and len(groups[key]) > 1:
            members = [tab[j] for j in groups[key]]
            assert all(m["source_hand"] == r["source_hand"] and m["page"] == r["page"] for m in members)
            locator = f"表1 p.{r['page']} {key[1]} 组内序号 " + "、".join(m["ordinal"] for m in members)
            grade = "set"
            how = "同简集合"
            method = f"同简同字共{len(members)}例，与全库数量一致。未确定单例顺序"
        else:
            grade = "indirect"
            how = "位置待核"
            method = "图形有相似处，同简另有残字，无法排除其他对应"
        output.append(
            {
                "image_id": uid,
                "source_group": r["source_hand"],
                "printed": r["printed_glyph"],
                "locator": locator,
                "method": method,
                "url": r["url"],
                "grade": grade,
                "alignment": how,
                "image_score": s["match"],
                "margin": s["margin"],
            }
        )
    return output


def collect(pool, old):
    checks = keyed(read(DATA / "shi/checks.csv"))
    rows = []
    for fn in ["kept", "added"]:
        parts = read(DATA / f"shi/{fn}.csv")
        for r in parts:
            uid = r["image_id"]
            assert (uid in old) == (fn == "kept")
            s = checks[uid]
            assert s["result"] in ("automatic", "visual") and s["glyph"] == pool[uid]["glyph"]
            r["alignment"] = "图形自动" if s["result"] == "automatic" else "逐图复核"
            r.update(image_score=s["similarity"], margin=s["delta"])
            rows.append(("史桢英", r))
    assert {r["image_id"] for _, r in rows} == {u for u, c in checks.items() if c["result"] != "exclude"}
    rows.extend(("肖芸晓表1", r) for r in table1(pool, old))
    for title, name in [
        ("肖芸晓增补", "xiao/added.csv"),
        ("肖芸晓引文", "xiao/context.csv"),
        ("赖怡璇", "lai/added.csv"),
        ("李松儒", "li.csv"),
    ]:
        for r in read(DATA / name):
            r["alignment"] = "释字定位" if r["grade"] == "direct" else "间接线索"
            rows.append((title, r))
    refs = keyed(
        [
            json.loads(l)
            for l in (DATA.parent / "sources.jsonl").read_text(encoding="utf-8-sig").splitlines()
        ],
        "id",
    )
    evidence = []
    for title, r in rows:
        uid = r["image_id"]
        g = pool[uid]
        group = r["source_group"]
        src = SOURCE[group.split(":")[0]]
        assert r["grade"] in ("direct", "set", "indirect")
        assert r["url"].split("#")[0] == refs[src]["url"]
        if uid in old and r["grade"] == "direct":
            assert group == old[uid]["source_group"]
        compared = r["alignment"] in {"逐图复核", "图形自动"}
        evidence.append(
            {
                "image_id": uid,
                "slip_id": g["slip_id"],
                "article": g["article"],
                "title": g["title"],
                "glyph": g["glyph"],
                "source": src,
                "source_group": group,
                "printed": r["printed"],
                "locator": r["locator"],
                "method": r["method"],
                "review": "待专家复核",
                "eligible": False,
                "url": r["url"],
                "grade": r["grade"],
                "alignment": r["alignment"],
                "image_score": r["image_score"] if compared else "",
                "margin": r["margin"] if compared else "",
                "batch": title,
                "previous": uid in old,
                "used_for_build": refs[src]["used_for_build"],
                "disputed": src == "yue_shi2018",
            }
        )
    return sorted(evidence, key=lambda r: (r["image_id"], r["grade"], r["source_group"]))


def split(evidence, old):
    # Keep evidence for every source. Never merge identities across papers by voting.
    direct = keyed([r for r in evidence if r["grade"] == "direct"])
    if not set(old) <= direct.keys():
        raise ValueError("Unaccounted first-round labels")
    added = [r for u, r in direct.items() if u not in old]
    sets = [r for r in evidence if r["grade"] == "set" and r["image_id"] not in direct]
    keyed(sets)
    reserve = [r for r in evidence if r["grade"] == "indirect"]
    return list(direct.values()), added, sets, reserve


def describe(rows):
    return {k: len({r[k] for r in rows}) for k in ["image_id", "slip_id", "article", "glyph"]}


def count(rows, key):
    return dict(sorted(Counter(r[key] for r in rows).items()))


def build(dest=REPORT):
    pool = keyed(read_manifest())
    old = keyed(read(REPORT.parent / "weak_labels.csv"))
    assert len(pool) == 15000 and len(old) == 450
    evidence = collect(pool, old)
    labels, added, sets, reserve = split(evidence, old)
    expanded = labels + sets
    stats = {
        "pool": describe(list(pool.values())),
        "previous": describe(list(old.values())),
        "direct": describe(labels),
        "added": describe(added),
        "set_only": describe(sets),
        "including_sets": describe(expanded),
        "reserve": describe(reserve),
        "reserve_rows": len(reserve),
        "reserve_only": len({r["image_id"] for r in reserve} - {r["image_id"] for r in expanded}),
        "added_by_batch": count(added, "batch"),
        "added_by_alignment": count(added, "alignment"),
        "direct_by_alignment": count(labels, "alignment"),
        "by_source_group": count(labels, "source_group"),
        "reused": sum(r["used_for_build"] for r in labels),
        "disputed": sum(r["disputed"] for r in labels),
        "expert_verified": 0,
    }
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for name, rows in [
        ("weak_labels", labels),
        ("added", added),
        ("set_only", sets),
        ("reserve", reserve),
        ("evidence", evidence),
    ]:
        write(dest / (name + ".csv"), rows)
    (dest / "summary.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    (dest / "index.html").write_text(render(evidence, stats), encoding="utf8")
    return stats


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, indent=2))
