"""Verify the pinned upstream release and probe its official download links."""

import csv
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

REPO = "LMJ557557/Dataset-of-Tsinghua-Bamboo-Slip-Scribe-Verification-Using-Siamese-Networks"
COMMIT = "19ec700915f538b40a9c5b303407345107d4da85"
PAPER = "https://www.nature.com/articles/s40494-026-02416-8"
DRIVE_IDS = ["1D6E47pCHbLsjhLQJjIu7UuWGumsbar_u", "1gtVxEnk1iBs7OP1CDIclcMa28GD3WKCr"]
# The second share was replaced by the first in the pinned commit.
BAIDU_SHARES = [("fV0Sbhys0KE_SzZw7ZCLWw", "7ghx"), ("9BudUNEqStoAemdKSBzGUA", "9999")]


def fetch(url, headers=None, data=None, limit=650_000):
    request = Request(url, data=data, headers={"User-Agent": "Mozilla/5.0", **(headers or {})})
    try:
        response = urlopen(request, timeout=20)
    except HTTPError as exc:
        response = exc
    with response:
        return response.status, response.geturl(), response.read(limit)


def drive_status(file_id):
    page = f"https://drive.google.com/file/d/{file_id}/view?usp=drive_link"
    http, _, _ = fetch(page, limit=200)
    download = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
    download_http, final, first_bytes = fetch(download, headers={"Range": "bytes=0-511"}, limit=512)
    return {"url": page, "http": http, "download_http": download_http,
            "download_final_host": urlsplit(final).hostname,
            "download_is_html": b"<html" in first_bytes.lower() or b"<!doctype html" in first_bytes.lower()}


def baidu_status(short_id, password):
    base = "https://pan.baidu.com"
    page = f"{base}/s/1{short_id}?pwd={password}"
    http, _, data = fetch(page)
    body = data.decode("utf-8", errors="replace")
    title = re.search(r"<title>([^<>]*)</title>", body)
    result = {"url": page, "http": http, "title": title.group(1) if title else None}
    ids = re.search(r'share_uk:"(\d+)",\s*shareid:"(\d+)"', body)
    if ids:
        common = {"Referer": page}
        query = urlencode({"surl": short_id, "web": 1, "clienttype": 0, "channel": "chunlei"})
        _, _, verification = fetch(f"{base}/share/verify?{query}", common, urlencode({"pwd": password}).encode())
        reply = json.loads(verification)
        result["verify_errno"] = reply.get("errno")
        if reply.get("randsk"):
            common["Cookie"] = "BDCLND=" + reply["randsk"]
            query = urlencode({"uk": ids[1], "shareid": ids[2], "root": 1, "page": 1,
                               "num": 100, "web": 1, "clienttype": 0, "channel": "chunlei"})
            _, _, listing = fetch(f"{base}/share/list?{query}", common)
            reply = json.loads(listing)
            result.update(list_errno=reply.get("errno"), list_message=reply.get("show_msg"))
    return result


def check_sources(root):
    raw = root / "data/raw"
    reports = root / "reports"
    raw.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    status = {"checked_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
              "paper": PAPER, "repository": f"https://github.com/{REPO}", "commit": COMMIT,
              "documents": [], "public_checks": []}
    for name in ("README.md", "LICENSE"):
        url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{name}"
        http, _, data = fetch(url)
        if http != 200:
            raise RuntimeError(f"{url} returned {http}")
        file = raw / f"upstream_{name}"
        if file.exists() and file.read_bytes() != data:
            raise ValueError(f"Local copy differs from pinned upstream: {file}")
        if not file.exists():
            file.write_bytes(data)
        file.chmod(0o444)
        status["documents"].append({"file": str(file.relative_to(root)), "url": url, "bytes": len(data),
                                    "sha256": hashlib.sha256(data).hexdigest()})
    readme = (raw / "upstream_README.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\|\s*([A-Za-z ]+?)\s*\|\s*([\d,]+)\s*\|\s*([\d,]+)\s*\|\s*([\d,]+)\s*\|", readme, re.M)
    if len(rows) != 11:
        raise ValueError("Unexpected table in pinned README")
    with (reports / "published_counts.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["scribe_id", "published_train", "published_validation", "published_total"])
        for label, *counts in rows:
            writer.writerow([label, *[int(n.replace(",", "")) for n in counts]])
    for function, args in [(drive_status, (i,)) for i in DRIVE_IDS] + [(baidu_status, s) for s in BAIDU_SHARES]:
        try:
            status["public_checks"].append(function(*args))
        except (URLError, TimeoutError, ValueError, OSError) as exc:
            status["public_checks"].append({"source": args[0], "error": str(exc)})
    output = reports / "source_status.json"
    output.write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output
