"""Extract and validate just the bamboo subset in the follow-up authors' historical public tree."""

import argparse
import csv
import hashlib
import io
import json
import subprocess
import tarfile
import tempfile
from collections import Counter
from pathlib import Path, PurePosixPath

from PIL import Image

URL = "https://github.com/dimiliakop/ScribeVerification.git"
COMMIT = "8bfcc7a9f35b9bfc537a5c0041637e1578db2670"
PREFIX = "data/BambooSlipsDataset"
LABELS = {"Bao Xun", "Bie Gua", "Cheng Wu", "Chu Ju", "Feng Xu Zhi Ming", "Guan Zhong",
          "Huang Men", "Liang Chen", "Ming Xun", "Shi Fa", "Yin Zhi"}


def extract(repository, root):
    raw, reports = root / "data/raw", root / "reports"
    raw.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    labels, inventory = [], []
    command = ["git", "-C", str(repository), "archive", "--format=tar", COMMIT, PREFIX]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as archive:
            for member in archive:
                if member.isdir():
                    continue
                path = PurePosixPath(member.name)
                if (not member.isfile() or len(path.parts) != 5 or path.parts[:2] != ("data", "BambooSlipsDataset")
                    or ".." in path.parts or path.suffix.lower() != ".png" or path.parts[2] not in {"train", "test"}):
                    raise ValueError(f"Unexpected member: {path}")
                source_split, source_scribe, name = path.parts[2:]
                scribe = "Cheng Wu" if source_scribe == "Cheng WU" else source_scribe
                if scribe not in LABELS:
                    raise ValueError(f"Unknown label {scribe!r} in source")
                data = archive.extractfile(member).read()
                digest = hashlib.sha256(data).hexdigest()
                record = {"source_path": member.name, "bytes": len(data), "sha256": digest,
                          "source_split": source_split, "scribe_id": scribe}
                try:
                    with Image.open(io.BytesIO(data)) as image:
                        if image.format != "PNG":
                            raise ValueError("not PNG")
                        image.verify()
                    with Image.open(io.BytesIO(data)) as image:
                        image.load()
                except (ValueError, SyntaxError, OSError) as exc:
                    record["status"] = "empty" if not data else "decode_failed"
                    record["error"] = type(exc).__name__
                else:
                    record["status"] = "ok"
                    relative = Path("followup", source_split, source_scribe, name)
                    target = raw / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if target.exists():
                        if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                            raise ValueError(f"Modified raw file: {target}")
                    else:
                        target.write_bytes(data)
                    target.chmod(0o444)
                    labels.append({"path": relative.as_posix(), "scribe_id": scribe, "source_split": source_split,
                                   "label_source": f"{COMMIT}:{member.name}"})
                inventory.append(record)
        if proc.wait() != 0:
            raise RuntimeError("git archive did not complete")
    files = [(reports / "historical_inventory.csv", inventory,
              ["source_path", "source_split", "scribe_id", "bytes", "sha256", "status", "error"]),
             (raw / "labels.csv", labels, ["path", "scribe_id", "source_split", "label_source"])]
    for file, rows, fields in files:
        with file.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    summary = {"repository": URL, "commit": COMMIT, "path": PREFIX, "entries": len(inventory),
               "status": dict(Counter(r["status"] for r in inventory)),
               "usable_by_split": dict(Counter(r["source_split"] for r in labels)),
               "archive_sha256_list": "historical_inventory.csv"}
    (reports / "historical_recovery.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--repository", type=Path, help="Reuse an existing clone containing the pinned commit")
    cli.add_argument("--root", type=Path, default=Path.cwd())
    args = cli.parse_args()
    if args.repository:
        extract(args.repository.resolve(), args.root.resolve())
    else:
        with tempfile.TemporaryDirectory() as temp:
            subprocess.run(["git", "init", "--bare", "-q", temp], check=True)
            subprocess.run(["git", "-C", temp, "fetch", "--depth", "1", "--no-tags", URL, COMMIT], check=True)
            extract(Path(temp), args.root.resolve())


if __name__ == "__main__":
    main()
