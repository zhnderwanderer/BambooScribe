"""Compile the agent's literature ledger, then compare a frozen copy with CHUBS.

python -m bambooscribe.scribe_evidence freeze
python -m bambooscribe.scribe_evidence compare
No model imports, no remote API, no updates to the existing datasets.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict, deque
from hashlib import sha256
from itertools import combinations, product

from .scribe_retrieve import INPUT, ROOT, read_manifest

OUT = ROOT / "reports/scribe_evidence"
REL = {"same": "同手", "different": "异手", "correction": "校补", "other": "背景"}
POST = {"05E", "07D"}
BASE = ROOT / "gpu4060/pool.csv"


def items(path):
    if path.suffix == ".jsonl":
        return [json.loads(s) for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def table(path, rows, fields=None):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields or rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


def key(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf8")).hexdigest()


def project(row):
    """Within-statement expansion for comparison only, with no transitive closure."""
    if not row["count"] or row["level"] != "篇目":
        return []
    labels, kind, relation = row["codes"], row["structure"], row["relation"]
    if kind in ("within", "participation"):
        return []
    if kind in ("1:4", "2:2"):
        left, right = map(int, kind.split(":"))
        if left + right != len(labels) or relation != "different":
            raise ValueError(row["id"])
        pairs = product(labels[:left], labels[left:])
    elif (kind, relation) in {("distinct", "different"), ("group", "same")}:
        pairs = combinations(labels, 2)
    elif kind == "group" and relation == "different" and row["scope"] != "内":
        # One side entirely external. Never treat the remaining side as mutually different.
        return []
    else:
        raise ValueError(f"Unspecified relation structure: {row['id']}")
    return [tuple(sorted(p)) for p in pairs]


def path(graph, src, dst):
    queue = deque([(src, [src])])
    seen = {src}
    while queue:
        here, trace = queue.popleft()
        if here == dst:
            return " ".join(trace)
        for other, ids in sorted(graph[here].items()):
            if other not in seen:
                queue.append((other, trace + ["[" + ",".join(ids) + "]", other]))
                seen.add(other)
    return ""


def pair_index(rows):
    pairs = defaultdict(lambda: {"same": [], "different": []})
    graph = defaultdict(dict)
    for row in rows:
        for a, b in project(row):
            ids = pairs[a, b][row["relation"]]
            ids.append(row["id"])
            if row["relation"] == "same":
                graph[a][b] = graph[b][a] = ids
    return pairs, graph


def check(rows, sources, index):
    seen = {r["id"]: r for r in rows}
    if len(seen) != len(rows):
        raise ValueError("Repeated claim ID")
    for r in rows:
        if not all(
            r.get(k) for k in ("quote", "origin", "locator", "stance", "certainty", "left", "right")
        ):
            raise ValueError(r["id"])
        if r["source"] not in sources or r["relation"] not in REL:
            raise ValueError(r["id"])
        if len(set(r["codes"])) != len(r["codes"]) or set(r["codes"]) - index.keys():
            raise ValueError(r["id"])
        if r["scope"] not in {"外", "内", "混合"} or (r["scope"] == "外") != (not r["codes"]):
            raise ValueError(r["id"])
        target = r["duplicate_of"]
        if target and (
            r["count"] or not seen[target]["count"] or seen[target]["relation"] != r["relation"]
        ):
            raise ValueError(f"Bad provenance link: {r['id']}")
        if r["count"] and (r["relation"] == "other" or r["level"] == "背景"):
            raise ValueError(r["id"])


def example_index(folder, images, titles):
    # Only one-to-one matches with lexical support enter this separate queue.
    rows = []
    xiao = items(folder / "xiao_examples.csv")
    shi = items(folder / "shi_examples.csv")
    for r in xiao:
        if r["status"] == "unique":
            rows.append(
                (
                    "xiao2024",
                    "xiao2024:A",
                    r["image_id"],
                    r["printed_glyph"],
                    f"表1 p.{r['page']} {r['printed_glyph']} #{r['ordinal']}",
                    r["url"],
                    "同简释字唯一，原表无字序",
                )
            )
    for r in shi:
        if r["status"] == "坐标与释字吻合" and r["section"] != "编号说明":
            hand = "A" if r["image_id"][:3] in {"07A", "07B"} else "B"
            rows.append(
                (
                    "yue_shi2018",
                    "yue_shi2018:" + hand,
                    r["image_id"],
                    r["section"],
                    r["original_ref"] + " " + r["illustration"],
                    r["source_url"],
                    "篇简字序与整字小节相符",
                )
            )
    data = []
    for src, hand, uid, printed, loc, url, method in rows:
        glyph = images[uid]
        if src == "xiao2024":
            matched = glyph["glyph"].split("（")[0].rstrip("=") == printed
        else:
            matched = glyph["glyph"].replace("爲", "為") in printed.split("|")
        if not matched:
            raise ValueError(f"Example mismatch: {uid}")
        data.append(
            {
                "image_id": uid,
                "slip_id": glyph["slip_id"],
                "article": glyph["article"],
                "title": titles[glyph["article"]],
                "glyph": glyph["glyph"],
                "source": src,
                "source_group": hand,
                "printed": printed,
                "locator": loc,
                "method": method,
                "review": "待核图",
                "eligible": False,
                "url": url,
            }
        )
    return data, {
        "shi_mentions": sum(int(r["mentions"]) for r in shi),
        "shi_coordinates": len(shi),
        "shi_status": Counter(r["status"] for r in shi),
        "xiao_examples": len(xiao),
        "xiao_status": Counter(r["status"] for r in xiao),
    }


def freeze(folder=INPUT, out=OUT):
    out.mkdir(exist_ok=True, parents=True)
    inventory = read_manifest()
    images = {r["image_id"]: r for r in inventory}
    titles = {r["article"]: r["title"] for r in inventory}
    slips = {r["slip_id"] for r in inventory}
    if (len(images), len(inventory), len(titles), len(slips)) != (15000, 15000, 36, 592):
        raise ValueError("Expected the published CHUBS reconstruction")
    source_list = items(folder / "sources.jsonl")
    sources = {s["id"]: s for s in source_list}
    if len(sources) != len(source_list):
        raise ValueError("Duplicate source")
    claims = items(folder / "claims.jsonl")
    check(claims, sources, titles)
    used = {s["id"] for s in sources.values() if s["used_for_build"]}
    overlap = {r["duplicate_of"] or r["id"] for r in claims if r["source"] in used}
    # Related versions are held out together, even for claims unique to the Chinese introduction.
    overlap.update(r["id"] for r in claims if r["source"] == "cr_li2020")
    ledger = []
    for r in claims:
        src = sources[r["source"]]
        category = (
            "计入"
            if r["count"]
            else "同链"
            if r["duplicate_of"]
            else "背景"
            if r["level"] == "背景"
            else "存疑"
        )
        ledger.append(
            {
                "id": r["id"],
                "label": REL[r["relation"]],
                "level": r["level"],
                "scope": r["scope"],
                "category": category,
                "duplicate_of": r["duplicate_of"],
                "left": r["left"],
                "right": r["right"],
                "articles": " ".join(r["codes"]),
                "position": r["position"],
                "alignment": r["alignment"],
                "source": r["source"],
                "author": src["author"],
                "year": src["year"],
                "title": src["title"],
                "locator": r["locator"],
                "quote": r["quote"],
                "origin": r["origin"],
                "stance": r["stance"],
                "certainty": r["certainty"],
                "used_source": src["used_for_build"],
                "used_chain": (r["duplicate_of"] or r["id"]) in overlap,
                "posthoc": bool(POST.intersection(r["codes"])),
                "review": "待人工复核",
                "eligible": False,
                "note": r["note"],
                "url": src["url"],
                "access": src["access"],
            }
        )
    table(out / "evidence.csv", ledger)
    accepted = [r for r in claims if r["count"]]
    examples, metrics = example_index(folder, images, titles)
    full = {r["image_id"]: r for r in items(folder / "full_index_check.jsonl")}
    for e in examples:
        if e["source"] == "xiao2024":
            check_row = full[e["image_id"]]
            if check_row["matches"] != 1 or check_row["glyph"] != e["printed"]:
                raise ValueError(e["image_id"])
            e["method"] = "原库同简释字唯一，原表无字序"
    table(out / "example_candidates.csv", examples)
    local = items(folder / "local_check.jsonl")
    by_id = {r["id"]: r for r in ledger}
    weak = list(examples)
    for check_row in local:
        row = by_id[check_row["id"]]
        uid = check_row["image_id"]
        if uid != row["position"] or row["level"] != "字位":
            raise ValueError(uid)
        if uid not in images or not check_row["group"]:
            continue
        g = images[uid]
        weak.append(
            {
                "image_id": uid,
                "slip_id": g["slip_id"],
                "article": g["article"],
                "title": g["title"],
                "glyph": g["glyph"],
                "source": row["source"],
                "source_group": check_row["group"],
                "printed": row["quote"],
                "locator": row["locator"],
                "method": row["alignment"],
                "review": "待人工复核",
                "eligible": False,
                "url": row["url"],
            }
        )
    if len({r["image_id"] for r in weak}) != len(weak):
        raise ValueError("Multiple attributions for the same glyph require explicit review")
    table(out / "weak_labels.csv", weak)
    direct = {r["image_id"] for r in local if r["image_id"] in images}
    direct_slips = {images[uid]["slip_id"] for uid in direct}
    example_ids = {e["image_id"] for e in examples}
    pairs, graph = pair_index(accepted)
    compared = []
    conflicts = []
    for a, b in combinations(sorted(titles), 2):
        edge = pairs.get((a, b), {})
        pro, con = edge.get("same", []), edge.get("different", [])
        trace = path(graph, a, b) if con else ""
        status = "冲突" if trace and con else "同手" if pro else "异手" if con else "未知"
        row = {
            "a": a,
            "title_a": titles[a],
            "b": b,
            "title_b": titles[b],
            "same": " ".join(pro),
            "different": " ".join(con),
            "status": status,
            "conflict_path": trace,
        }
        compared.append(row)
        if trace:
            conflicts.append(row)
    table(out / "pairs.csv", compared)
    table(out / "conflicts.csv", conflicts, compared[0].keys())
    table(
        out / "local_candidates.csv",
        [
            r
            for r in ledger
            if r["category"] == "计入" and r["level"] in {"简组", "字位", "简号", "局部"}
        ],
    )
    queue = [
        {"id": r["id"], "reviewer": "", "verdict": "", "locator": "", "mapping": "", "note": ""}
        for r in accepted
    ]
    # Human decisions live separately in data, never in the generated report directory.
    table(out / "review_template.csv", queue)
    coverage = []
    for code in sorted(titles):
        matches = [r for r in accepted if code in r["codes"]]
        pairs_for = [r for r in accepted if any(code in p for p in project(r))]
        covered = [r for r in examples if r["article"] == code]
        coverage.append(
            {
                "code": code,
                "title": titles[code],
                "slips": sum(s.startswith(code + "-") for s in slips),
                "images": sum(r["article"] == code for r in inventory),
                "records": len(matches),
                "claim_ids": " ".join(r["id"] for r in matches),
                "across_articles": len(pairs_for),
                "examples": len({e["image_id"] for e in covered}),
                "example_slips": len({e["slip_id"] for e in covered}),
            }
        )
    table(out / "coverage.csv", coverage)
    stats = dict(
        sources=len(sources),
        raw=len(claims),
        categories=Counter(r["category"] for r in ledger),
        counted=len(accepted),
        scope=Counter(r["scope"] for r in accepted),
        relations=Counter(r["relation"] for r in accepted),
        levels=Counter(r["level"] for r in accepted),
        in_set=Counter(r["relation"] for r in accepted if r["scope"] == "内"),
        in_set_levels=Counter(r["level"] for r in accepted if r["scope"] == "内"),
        in_set_chapters=Counter(
            r["relation"] for r in accepted if r["scope"] == "内" and r["level"] == "篇目"
        ),
        in_set_used=sum(r["scope"] == "内" and r["id"] in overlap for r in accepted),
        in_set_posthoc=sum(r["scope"] == "内" and bool(POST.intersection(r["codes"])) for r in accepted),
        in_set_other=sum(
            r["scope"] == "内" and r["id"] not in overlap and not POST.intersection(r["codes"])
            for r in accepted
        ),
        pair_status=Counter(r["status"] for r in compared),
        articles_touched=sum(c["records"] > 0 for c in coverage),
        articles_projected=sum(c["across_articles"] > 0 for c in coverage),
        articles_in_set=len({c for r in accepted if r["scope"] == "内" for c in r["codes"]}),
        examples=len(example_ids),
        example_slips=len({images[e]["slip_id"] for e in example_ids}),
        example_titles=len({images[e]["article"] for e in example_ids}),
        example_groups=Counter(e["source_group"] for e in examples),
        **metrics,
        pair_claims=sum(bool(project(r)) for r in accepted),
        weak_glyphs=len(weak),
        weak_groups=Counter(r["source_group"] for r in weak),
        weak_slips=len({r["slip_id"] for r in weak}),
        direct_local_images=len(direct),
        direct_local_slips=len(direct_slips),
        direct_whole_slips=sum(r["level"] == "简号" and r["scope"] == "内" for r in accepted),
        approved=0,
        evaluation_eligible=0,
        inferred=0,
    )
    dump(out / "summary.json", stats)
    stamp = {
        "manifest": key(inventory),
        "inputs": {
            p.name: key(items(p)) for p in sorted(folder.iterdir()) if p.suffix in {".csv", ".jsonl"}
        },
        "pairs": key(compared),
        "ledger": key(items(out / "evidence.csv")),
    }
    dump(out / "freeze.json", stamp)
    return stats


def compare(folder=INPUT, out=OUT, baseline=BASE):
    stamp = json.loads((out / "freeze.json").read_text(encoding="utf8"))
    rows = items(out / "pairs.csv")
    if (
        key(rows) != stamp["pairs"]
        or key(items(out / "evidence.csv")) != stamp["ledger"]
        or key(read_manifest()) != stamp["manifest"]
        or any(key(items(folder / name)) != digest for name, digest in stamp["inputs"].items())
    ):
        raise ValueError("Evidence changed. Re-freeze before comparing.")
    groups = defaultdict(set)
    for r in items(baseline):
        groups[r["code"]].add(r["proposed_group"])
    if len(groups) != 36 or any(len(v) != 1 for v in groups.values()):
        raise ValueError("Expected one candidate group for each of 36 articles")
    for r in rows:
        label = "同手" if groups[r["a"]] == groups[r["b"]] else "异手"
        r["original"] = label
        r["comparison"] = (
            r["status"]
            if r["status"] in {"未知", "冲突"}
            else "相符"
            if label == r["status"]
            else "与旧标相反"
        )
    table(out / "comparison.csv", rows)
    comparison = Counter(r["comparison"] for r in rows)
    comparison.setdefault("与旧标相反", 0)
    result = {
        "comparison": comparison,
        "by_relation": Counter(r["status"] + " / " + r["comparison"] for r in rows),
        "baseline_hash": key(items(baseline)),
    }
    dump(out / "comparison.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("freeze", "compare"))
    step = p.parse_args().step
    print(json.dumps((freeze if step == "freeze" else compare)(), ensure_ascii=False, indent=2))
