"""Render the feature-search and deployed SVM paths."""
from pathlib import Path
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from .visualize import chinese_style, save, plt


def draw(out=Path("reports/efe")):
    out.mkdir(parents=True, exist_ok=True)
    chinese_style()
    fig,ax=plt.subplots(figsize=(9.4,4.7))
    ax.set(xlim=(0,12),ylim=(0,6))
    ax.axis("off")
    def box(x,y,w,h,label,color):
        rect=FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.02,rounding_size=.09",lw=1.0,
                            edgecolor=color,facecolor=color+"12")
        ax.add_patch(rect)
        ax.text(x+w/2,y+h/2,label,va="center",ha="center",fontsize=10)
    def arrow(a,b,rad=0,dash=False):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=11,lw=1.1,
                                     color="#425953",linestyle="--" if dash else "-",
                                     connectionstyle=f"arc3,rad={rad}"))
    green,blue="#167061","#3268a2"
    ax.text(.15,5.65,"训练图内部的特征搜索",fontsize=12,color=green,weight="bold")
    for x,w,label in [(0.2,2.3,"训练图按已有分组分折\n每折独立配对"),
                      (3.25,2.3,"候选特征程序\n每组 1–8 个表达式"),
                      (6.3,2.4,"固定 RBF-SVM\n三折平均 ROC-AUC"),
                      (9.45,2.3,"每种搜索选出一组\n冻结特征程序")]:
        box(x,4,w,1,label,green)
    for a,b in [(2.5,3.25),(5.55,6.3),(8.7,9.45)]:
        arrow((a,4.5),(b,4.5))
    arrow((7.5,3.98),(4.4,3.98),-.23,True)
    ax.text(5.95,3.24,"进化组据上轮评分修改特征",ha="center",fontsize=9,color=green)
    ax.plot([.15,11.75],[2.8,2.8],color="#c7d2ce",lw=.7)
    ax.text(.15,2.38,"验证与测试时的判断流程",fontsize=12,color=blue,weight="bold")
    for x,w,label in [(0.2,2.3,"输入两幅单字图\n提取相同的图像特征"),
                      (3.25,2.3,"构造成对描述\n加入锁定的特征程序"),
                      (6.3,2.4,"按预定消融配置\n可加入 KISSME 距离"),
                      (9.45,2.3,"SVM 打分\n用验证阈值判定")]:
        box(x,.9,w,1,label,blue)
    for a,b in [(2.5,3.25),(5.55,6.3),(8.7,9.45)]:
        arrow((a,1.4),(b,1.4))
    ax.text(.2,.25,"两条特征路线分别采用传统笔迹描述、传统笔迹描述加冻结 DINOv2。",fontsize=9,color="#485650")
    save(fig,out,"feature_search_workflow")


if __name__=="__main__":
    draw()
