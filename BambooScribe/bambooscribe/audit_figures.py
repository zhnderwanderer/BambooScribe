"""Visual summaries of the historical image audit, independent of model outcomes."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


def render(root):
    from matplotlib import pyplot as plt

    base = root / "reports/image_audit"
    data = pd.read_parquet(root / "data/processed/metadata.parquet").set_index("image_id")
    observed = data.groupby(["scribe_id", "source_split"]).size().unstack(fill_value=0)
    observed = observed.add_prefix("recovered_")
    published = pd.read_csv(root / "reports/published_counts.csv").set_index("scribe_id")
    groups = published.join(observed).sort_values("published_total", ascending=False)
    groups["recovered_total"] = groups.recovered_train + groups.recovered_test
    groups["recovered_over_published"] = groups.recovered_total / groups.published_total
    groups.to_csv(base / "available_by_scribe.csv")
    with plt.rc_context({"font.size": 9, "svg.fonttype": "none"}):
        fig, ax = plt.subplots(figsize=(8.3, 4.7), layout="constrained")
        positions = np.arange(len(groups))
        ax.barh(positions, groups.published_total, color="#d9e4e3", height=0.68, label="Wang et al. published count")
        ax.barh(positions, groups.recovered_total, color="#22776b", height=0.36, label="Decoded historical files")
        for pos, n in enumerate(groups.published_total):
            ax.text(n + 60, pos, f"{groups.recovered_total.iloc[pos]:,} / {n:,}", va="center", fontsize=8)
        ax.set(yticks=positions, yticklabels=groups.index, xlabel="Single-character images", xlim=(0, 6500))
        ax.invert_yaxis()
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.legend(loc="lower right", frameon=False)
        for ext in ["png", "svg"]:
            fig.savefig(base / f"available_by_scribe.{ext}", dpi=300)
        plt.close(fig)
    quality = []
    for row in data.itertuples():
        with Image.open(root / row.path) as im:
            pix = np.asarray(im.convert("RGB"), dtype=np.int16)
            gray = np.asarray(im.convert("L"))
        edge = np.concatenate((gray[0], gray[-1], gray[1:-1, 0], gray[1:-1, -1]))
        quality.append({"image_id": row.Index, "scribe_id": row.scribe_id, "source_split": row.source_split,
                        "edge_median": float(np.median(edge)), "white_fraction": float(np.mean(gray == 255)),
                        "distinct_gray_values": len(np.unique(gray)),
                        "equal_rgb_channels": bool(np.all(pix[:, :, 0] == pix[:, :, 1]) and
                                                   np.all(pix[:, :, 0] == pix[:, :, 2]))})
    q = pd.DataFrame(quality)
    q.to_csv(base / "image_quality.csv", index=False)
    q.groupby("scribe_id").agg(count=("image_id", "size"), edge_median=("edge_median", "median"),
                                images_edge_below_250=("edge_median", lambda x: int((x < 250).sum())),
                                median_white_fraction=("white_fraction", "median"),
                                median_tonal_levels=("distinct_gray_values", "median"),
                                equal_rgb_channels=("equal_rgb_channels", "sum")).to_csv(base / "quality_by_scribe.csv")
    edges = pd.read_csv(base / "duplicate_candidates.csv")
    if not edges.empty:
        shown = edges.head(36)
        sheet = Image.new("RGB", (570, ((len(shown) + 1) // 2) * 155), "white")
        draw = ImageDraw.Draw(sheet)
        for i, pair in shown.iterrows():
            x, y = (i % 2) * 285, (i // 2) * 155
            a, b = data.loc[pair.image_a], data.loc[pair.image_b]
            draw.text((x + 2, y + 1), f"{i + 1}. {a.scribe_id} / {b.scribe_id}", fill="black")
            draw.text((x + 2, y + 14), f"{a.source_split} / {b.source_split}; hamming={pair.hamming}", fill="black")
            for k, row in enumerate([a, b]):
                with Image.open(root / row.path) as im:
                    thumb = im.convert("RGB")
                    thumb.thumbnail((115, 115))
                    sheet.paste(thumb, (x + k * 135, y + 35))
        sheet.save(base / "duplicate_candidates.png", dpi=(300, 300))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path.cwd())
    render(cli.parse_args().root.resolve())
