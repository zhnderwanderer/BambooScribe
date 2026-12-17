"""Merge the archival slip matches with the separate literature-based slip expansion."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from .scribe_expand import DATA, REPORT, ROOT, keyed, read, write

STUDY = ROOT / "reports/slip_study"
BASE = REPORT.parent / "same_slip"
OUT = REPORT.parent / "slip_merge"
SOURCE_PATH = re.compile(r"glyphs/([^/]+)/清華簡_([0-9]{2}[A-Z])-([^_]+)_([^_]+)_([^/]+)\.png")


def valid_match(row):
    return float(row["score"]) >= 0.95 and float(row["gap"]) >= 0.10 and int(row["mutual"]) == 1


def historical_hits(pool, glyphs):
    """Match full archive paths. An off-sample anchor can never become an output image."""
    raw = read(STUDY / "matched_768.csv")
    keyed(raw, "chubs_path")
    archive = keyed(read(DATA / "archive.csv"))
    seen_slips = {r["slip_id"] for r in glyphs.values()}
    records = []
    for r in raw:
        if not valid_match(r):
            continue
        parsed = SOURCE_PATH.fullmatch(r["chubs_path"])
        if not parsed:
            raise ValueError("Unrecognized archive path: " + r["chubs_path"])
        char, art, title, num, uid = parsed.groups()
        code, digits, _ = uid.split("-")
        if code != art:
            raise ValueError("Article mismatch: " + uid)
        slip = ""
        if not num.isdigit() or not digits.isdigit():
            status = "non_numeric"
        else:
            if int(num) != int(digits) or archive[uid]["glyph"] != char:
                raise ValueError("Archive ID mismatch: " + uid)
            slip = f"{art}-{int(num)}"
            if slip not in seen_slips:
                status = "outside_slips"
            elif uid not in pool or pool[uid]["zip_path"] != r["chubs_path"]:
                raise ValueError("Unverified original path: " + uid)
            elif uid not in glyphs:
                status = "same_slip_extra"
            else:
                g = glyphs[uid]
                if (g["slip_id"], g["glyph"], g["title"]) != (slip, char, title):
                    raise ValueError("Within-sample mismatch: " + uid)
                status = "in_15k"
        records.append({"image_id": uid, "slip_id": slip, "glyph": char, "status": status, **r})
    keyed(records)
    return records


def summarize(hits):
    """Same rule as scripts/slip_study.trace. Two copies of one glyph count once."""
    kinds = len({r["glyph"] for r in hits})
    labels = {r["scribe_id"] for r in hits}
    if len(labels) > 1:
        return "conflict", "", kinds
    if not labels:
        return "unlinked", "", 0
    return ("repeated" if kinds >= 2 else "single_type"), next(iter(labels)), kinds


def decision(summary, direct, *, allow_single=False, retain_direct=False):
    status, group, _ = summary
    if status in ("unlinked", "conflict"):
        return ""
    if status == "repeated" or allow_single or (direct and retain_direct):
        return group
    return ""


def measure(ids, glyphs, base, refs):
    return {
        "total": len(ids),
        "added": len(ids - base.keys()),
        "percent": round(100 * len(ids) / len(glyphs), 2),
        "slips": len({glyphs[u]["slip_id"] for u in ids}),
        "articles": len({glyphs[u]["article"] for u in ids}),
        "reference_categories": len({refs[u] for u in ids}),
        "split": dict(sorted(Counter(glyphs[u]["split"] for u in ids).items())),
    }


def build(out=OUT):
    out = Path(out)
    glyphs = keyed(read(STUDY / "glyph_links.csv"))
    published = keyed(read(STUDY / "slip_links.csv"), "slip_id")
    pool = keyed(read(ROOT / "gpu4060/pool.csv"), "locator")
    base = keyed(read(BASE / "weak_labels.csv"))
    held = {r["image_id"] for r in read(BASE / "all_assumed.csv") if r["hold"] == "True"}
    if not base.keys() <= glyphs.keys() or held & base.keys() or held != {"07D-72-21"}:
        raise ValueError("Unexpected seed or held-out ID")
    hits = historical_hits(pool, glyphs)
    raw_by_id = keyed([r for r in hits if r["status"] == "in_15k"])
    internal = defaultdict(list)
    expanded = defaultdict(list)
    by_slip = defaultdict(list)
    for uid, r in glyphs.items():
        by_slip[r["slip_id"]].append(uid)
        if raw_by_id.get(uid, {}).get("scribe_id", "") != r["historical_group"]:
            raise ValueError("Disagreement with the repository glyph index: " + uid)
        if uid in base and (base[uid]["slip_id"], base[uid]["split"]) != (r["slip_id"], r["split"]):
            raise ValueError("Seed location mismatch: " + uid)
    for r in hits:
        if r["status"] == "in_15k":
            internal[r["slip_id"]].append(r)
        if r["status"] in ("in_15k", "same_slip_extra"):
            expanded[r["slip_id"]].append(r)
    scopes = {
        name: set(base)
        for name in (
            "literature",
            "matched_images_only",
            "repo_two_types",
            "extended_two_types",
            "recommended",
            "repo_one_type",
            "extended_one_type",
        )
    }
    audit, merged, strict = [], [], []
    for slip, ids in by_slip.items():
        prev = published[slip]
        source = internal[slip]
        full = expanded[slip]
        std = summarize(source)
        ext = summarize(full)
        if (std[0], len(source), std[2], {r["image_id"] for r in source}) != (
            prev["link_status"],
            int(prev["hits"]),
            int(prev["types"]),
            set(prev["evidence_ids"].split()),
        ):
            raise ValueError("Disagreement with the repository slip index: " + slip)
        if (std[1] if std[0] == "repeated" else "") != prev["group_candidate"]:
            raise ValueError("Incorrect archival group: " + slip)
        if len({glyphs[u]["split"] for u in ids}) != 1:
            raise ValueError("Cross-split slip: " + slip)
        refs = "|".join(sorted(r["image_id"] for r in full))
        literature = {base[u]["slip_groups"] for u in ids if u in base}
        if len(literature) > 1:
            raise ValueError("Inconsistent literature grouping: " + slip)
        count = 0
        for uid in ids:
            if uid in held:
                continue
            g = glyphs[uid]
            prior = base.get(uid, {})
            hit = raw_by_id.get(uid, {})
            direct = bool(hit)
            rules = {
                "matched_images_only": direct and ext[0] != "conflict",
                "repo_two_types": decision(std, direct),
                "extended_two_types": decision(ext, direct),
                "recommended": decision(ext, direct, retain_direct=True),
                "repo_one_type": decision(std, direct, allow_single=True),
                "extended_one_type": decision(ext, direct, allow_single=True),
            }
            for mode, enabled in rules.items():
                if enabled:
                    scopes[mode].add(uid)
            if uid not in scopes["extended_one_type"]:
                continue
            if prior:
                tier = "literature"
            elif rules["repo_two_types"]:
                tier = "repo_two_types"
            elif rules["extended_two_types"]:
                tier = "extra_two_types"
            elif direct:
                tier = "single_direct"
            else:
                tier = "single_propagation"
            count += int(bool(rules["recommended"]) and not prior)
            # A single-type spillover appears only in the exploratory export. Never
            # silently attach that group to literature rows in the primary dataset.
            hist = rules["recommended"] or (
                rules["extended_one_type"] if tier == "single_propagation" else ""
            )
            method = ""
            if hist:
                method = "match" if direct else ("two_types" if ext[0] == "repeated" else "one_type")
            merged.append(
                {
                    **{k: g[k] for k in ("image_id", "slip_id", "article", "title", "glyph", "split")},
                    "tier": tier,
                    "in_main": uid in scopes["recommended"],
                    "literature_basis": prior.get("basis", ""),
                    "literature_groups": prior.get("slip_groups", ""),
                    "direct_literature_group": prior.get("direct_group", ""),
                    "literature_ids": prior.get("anchor_ids", ""),
                    "disputed_literature": prior.get("disputed_group", ""),
                    "historical_group": hist,
                    "history_basis": method,
                    "match_score": hit.get("score", ""),
                    "match_gap": hit.get("gap", ""),
                    "types_15k": std[2],
                    "types_full": ext[2],
                    "historical_ids": refs if hist else "",
                    "note": prior.get("note", "")
                    or ("库内符号或未释字" if g["glyph"] in {"□", "○"} else ""),
                    "eligible": False,
                }
            )
            if uid in scopes["repo_two_types"]:
                # The strict replay may cite only the 655 sampled matches. Do not
                # attach the supplementary anchors even on a literature-only row.
                assigned = rules["repo_two_types"]
                strict.append(
                    {
                        **merged[-1],
                        "historical_group": assigned,
                        "history_basis": ("match" if direct else "two_types") if assigned else "",
                        "historical_ids": "|".join(sorted(r["image_id"] for r in source))
                        if assigned
                        else "",
                        "match_score": hit.get("score", "") if assigned else "",
                        "match_gap": hit.get("gap", "") if assigned else "",
                        "types_full": std[2],
                    }
                )
        audit.append(
            {
                "slip_id": slip,
                "article": prev["article"],
                "title": prev["title"],
                "split": glyphs[ids[0]]["split"],
                "images": len(ids),
                "literature_groups": next(iter(literature), ""),
                "hits_15k": len(source),
                "types_15k": std[2],
                "status_15k": std[0],
                "extra_hits": len(full) - len(source),
                "types_full": ext[2],
                "status_full": ext[0],
                "history_candidate": ext[1],
                "historical_ids": refs,
                "added_in_main": count,
                "held_ids": "|".join(sorted(held.intersection(ids))),
            }
        )
    merged.sort(key=lambda r: r["image_id"])
    main = [r for r in merged if r["in_main"]]
    added = [r for r in main if r["image_id"] not in base]
    if (
        keyed(main).keys() != scopes["recommended"]
        or keyed(merged).keys() != scopes["extended_one_type"]
    ):
        raise ValueError("Inconsistent output coverage")
    # Consult original chapter-based candidate groups only after assignment, for diagnostics.
    refs = {uid: pool[uid]["proposed_group"] for uid in glyphs}
    train = [r for r in main if r["split"] == "train"]
    stats = {
        "pool": len(glyphs),
        "held_ids": sorted(held),
        "hit_counts": dict(Counter(r["status"] for r in hits)),
        "slips_in_15k": dict(Counter(r["status_15k"] for r in audit)),
        "slips_expanded": dict(Counter(r["status_full"] for r in audit)),
        "by_policy": {k: measure(v, glyphs, base, refs) for k, v in scopes.items()},
        "added_by_tier": dict(Counter(r["tier"] for r in added)),
        "added_by_method": dict(Counter(r["history_basis"] for r in added)),
        "added_by_split": dict(Counter(r["split"] for r in added)),
        "overlap_slips": sum(
            bool(r["literature_groups"]) and r["status_full"] == "repeated" for r in audit
        ),
        "overlap_images": sum(bool(r["literature_groups"] and r["historical_group"]) for r in main),
        "historical_reference_mismatches": sum(
            bool(r["historical_group"]) and r["historical_group"] != refs[r["image_id"]] for r in main
        ),
    }
    comparison = []
    for ref in sorted(set(refs.values())):
        item = {"chapter_group_reference": ref, "original_size": sum(x == ref for x in refs.values())}
        item.update({k: sum(refs[u] == ref for u in ids) for k, ids in scopes.items()})
        item["net_added"] = item["recommended"] - item["literature"]
        item["train_in_main"] = sum(refs[r["image_id"]] == ref for r in train)
        comparison.append(item)
    out.mkdir(exist_ok=True, parents=True)
    for name, rows in [
        ("weak_labels", main),
        ("added", added),
        ("train_only", train),
        ("repo_two_types", sorted(strict, key=lambda r: r["image_id"])),
        ("single_type_extra", [r for r in merged if not r["in_main"]]),
        ("slip_audit", audit),
        ("match_audit", hits),
        ("by_group", comparison),
    ]:
        write(out / (name + ".csv"), rows)
    (out / "summary.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )
    return stats


if __name__ == "__main__":
    print(json.dumps(build(), indent=2, ensure_ascii=False))
