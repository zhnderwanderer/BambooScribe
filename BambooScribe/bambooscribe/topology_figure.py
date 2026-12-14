"""Illustrate ink connectivity on the two previously published Chu Ju examples."""
import numpy as np
from scipy import ndimage as ndi
from matplotlib.colors import ListedColormap

from .glyph_topology import betti
from .style_descriptors import ink_mask
from .topology_report import REPORT
from .visualize import chinese_style, plt


def draw():
    chinese_style()
    fig, axes = plt.subplots(2, 3, figsize=(9,6.4))
    fig.subplots_adjust(left=.06, right=.99, bottom=.11, top=.84, wspace=.05, hspace=.28)
    fig.text(.055,.94,"把笔画逐渐加粗，两张字图的连通块怎样变化？",fontsize=17,
             color="#153947",weight="bold")
    fig.text(.055,.89,"《楚居》书手类的两张测试图。深色为墨迹，橙色为被墨迹包围的空白。",fontsize=11,color="#4B5D65")
    colors = ListedColormap(["white","#123F4C","#FFAA52"])
    for i,number in enumerate(("0088","0016")):
        mask = ink_mask(f"data/raw/followup/test/Chu Ju/楚居{number}.png")
        inner = ndi.distance_transform_edt(np.pad(mask,1))[1:-1,1:-1]
        outer = ndi.distance_transform_edt(~mask)
        for j,view in enumerate((inner>3,mask,outer<=3)):
            ax = axes[i,j]
            regions, holes = betti(view)
            enclosed = ndi.binary_fill_holes(view) & ~view
            ax.imshow(view.astype(int)+2*enclosed,cmap=colors,vmin=0,vmax=2,interpolation="nearest")
            ax.set_axis_off()
            if i==0:
                ax.set_title(("向内收缩 3 像素","原始墨迹","向外扩张 3 像素")[j],loc="center",fontsize=12,color="#315664")
            ax.text(.5,-.07,f"{regions} 个连通块    {holes} 个孔洞",transform=ax.transAxes,
                    ha="center",fontsize=11,color="#173D49")
            if j==0:
                ax.text(-.13,.5,number,transform=ax.transAxes,ha="right",va="center",fontsize=11,color="#617681")
    fig.text(.055,.018,"按 224 × 224 像素计算。墨迹沿八个方向连通，空白沿上下左右四个方向连通。",fontsize=10,color="#586E77")
    REPORT.mkdir(exist_ok=True,parents=True)
    fig.savefig(REPORT/"connectivity.png",dpi=150,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    draw()
