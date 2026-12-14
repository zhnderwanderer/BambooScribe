"""Evaluate the audit pHash rule on the twelve known relatives in Wang et al., Fig. 8."""
import csv
import hashlib
from pathlib import Path

from PIL import Image, ImageOps

from .audit import phash


def main():
    source = Path('data/reference/wang_fig8.png')
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    if sha != 'b46d585547aa633617758116e6b2a7c002aae38d933272acd0289df16b0fb27f':
        raise ValueError('The figure layout is pinned to the 1000×614 source file')
    with Image.open(source) as image:
        gray = image.convert('L')
    # The publisher's first column is narrower. Trim grid separators from each
    # panel, otherwise preserve the published crops and their different margins.
    xs = (0,182,386,590,795,1000)
    ys = (0,205,409,614)
    rows=[]
    for i in range(3):
        patches=[gray.crop((xs[j]+2,ys[i]+2,xs[j+1]-2,ys[i+1]-2)) for j in range(5)]
        reference=phash(patches[0])
        for variant, patch in zip(['gray_inverse','crop','noise','rotation'],patches[1:]):
            normal=(reference ^ phash(patch)).bit_count()
            inverse=(reference ^ phash(ImageOps.invert(patch))).bit_count()
            rows.append((i+1,variant,normal,inverse,min(normal,inverse) <= 4))
    out=Path('reports/image_audit/figure8_phash.csv')
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['figure_row','variant','hamming','inverted_hamming','flagged_le4'])
        writer.writerows(rows)
    print(f'{sum(r[-1] for r in rows)} of {len(rows)} source-linked pairs flagged.')


if __name__=='__main__':
    main()
