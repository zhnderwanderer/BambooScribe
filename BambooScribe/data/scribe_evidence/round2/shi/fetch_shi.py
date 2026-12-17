"""Read public illustrations and pinned ZIP members. Cache only validated files."""

import hashlib
import re
import struct
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import requests

ARCHIVE = (
    "https://huggingface.co/datasets/chen-yingfa/CHUBS/resolve/"
    "c32ac9e157bf309255a6d22553fddefbac5212e8/glyphs.zip"
)
PAPER = "https://m.bsm.org.cn/?chujian/7899.html="
LOCAL = threading.local()


def session():
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
    return LOCAL.session


def valid(path, digest):
    return path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest


def materialize(path, data, digest):
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{path.name} differs from the pinned source")
    path.write_bytes(data)


def retrieve(start, end):
    # Reuse the server's temporary redirect for several reads, without persisting it.
    if not getattr(LOCAL, "zip_url", None):
        with session().get(ARCHIVE, stream=True, timeout=(10, 25)) as response:
            response.raise_for_status()
            LOCAL.zip_url = response.url
    with session().get(
        LOCAL.zip_url,
        stream=True,
        timeout=(10, 25),
        headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
    ) as response:
        expected = f"bytes {start}-{end}/267877307"
        if response.status_code != 206 or response.headers.get("Content-Range") != expected:
            LOCAL.zip_url = None
            raise OSError(f"Server did not honor range {start}-{end}")
        return response.content


def archive_files(job):
    start, end, group = job
    block = retrieve(start, end)
    if len(block) != end - start + 1:
        raise OSError("Short range")
    for row, dest in group:
        buf = block[int(row["offset"]) - start :]
        if buf[:4] != b"PK\x03\x04":
            raise ValueError("Bad ZIP member offset")
        nm, extra = struct.unpack_from("<HH", buf, 26)
        if buf[30 : 30 + nm] != row["zip_path"].encode("utf8"):
            raise ValueError("Bad ZIP member name")
        (method,) = struct.unpack_from("<H", buf, 8)
        index = 30 + nm + extra
        payload = buf[index : index + int(row["compressed"])]
        raw = zlib.decompress(payload, -15) if method == 8 else payload
        if len(raw) != int(row["size"]) or f"{zlib.crc32(raw):08x}" != row["crc32"]:
            raise ValueError("ZIP member checksum mismatch")
        materialize(dest, raw, row["sha256"])


def get_file(job):
    kind, payload = job
    for n in range(5):
        try:
            if kind == "zip":
                archive_files(payload)
            else:
                dest, digest = payload
                host = ("m", "www")[n % 2]
                url = f"https://{host}.bsm.org.cn/article_pics/pic18/180615/01/{dest.name}"
                with session().get(url, headers={"Referer": PAPER}, timeout=(8, 20)) as response:
                    response.raise_for_status()
                    materialize(dest, response.content, digest)
            return
        except (requests.RequestException, OSError):
            if n == 4:
                raise OSError("Network problem. Rerun to resume cached downloads.") from None
            time.sleep(n + 1)


def fetch(catalog, rows, cache):
    for name in ("figures", "originals"):
        (cache / name).mkdir(parents=True, exist_ok=True)
    jobs, groups = [], []
    for row in sorted(catalog, key=lambda c: int(c["offset"])):
        uid = row["image_id"]
        if not re.fullmatch(r"07[A-D]-\d{2}-\d{2}", uid):
            raise ValueError("Invalid image ID")
        for fig, digest in zip(rows[uid]["illustration"].split("|"), row["src_hashes"].split("|")):
            if not re.fullmatch(r"image\d{3}\.jpg", fig):
                raise ValueError("Invalid illustration name")
            dest = cache / "figures" / fig
            if not valid(dest, digest):
                jobs.append(("paper", (dest, digest)))
        dest = cache / "originals" / (uid + ".png")
        if valid(dest, row["sha256"]):
            continue
        pos = int(row["offset"])
        end = pos + int(row["compressed"]) + 256
        # Combine neighboring requests. Decode only the named members.
        if not groups or pos - groups[-1][1] > 65000 or pos - groups[-1][0] > 225000:
            groups.append([pos, end, []])
        groups[-1][1] = end
        groups[-1][2].append((row, dest))
    jobs.extend(("zip", g) for g in groups)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(get_file, jobs))
