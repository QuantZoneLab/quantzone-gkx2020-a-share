import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from cjk_plot_helper import configure_cjk_font, save_figure_verified
from gkx import MODELS, OUT, VIP

COLORS = ["#3167a1", "#cb6041", "#00877c", "#805ea7", "#b58118"]
INK = "#15324b"


def canvas(title, note, rows=1, cols=2, **kwargs):
    prop = configure_cjk_font()
    plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "axes.titleweight": "bold",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#a1b4c4", "font.size": 11, "legend.frameon": False})
    fig, axes = plt.subplots(rows, cols, figsize=(15, 8.4), **kwargs)
    fig.subplots_adjust(top=.82, bottom=.12, left=.075, right=.97, wspace=.24, hspace=.38)
    fig.text(.045, .925, title, weight="bold", size=21)
    fig.text(.046, .868, note, size=12, color="#506677")
    fig.text(.045, .035, "QuantZone    /    A 股机器学习定价研究                                          2017.01 — 2026.12", color="#526c7d", size=10)
    return fig, axes, prop


def save(fig, prop, name):
    path = save_figure_verified(fig, OUT / "figures" / name, prop, dpi=240, facecolor="white")
    plt.close(fig)
    print(path.name, "字体", prop.get_name(), "缺字警告 0")
    return path


def grid(ax, title):
    ax.set_title(title, loc="left", pad=10, fontsize=13)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dfe6eb", lw=.7)


def charts(nav, fees, vip, families, comparison):
    images = []
    fig, axes, prop = canvas("最高预测组的扣费净值", "月末分组，次月首个交易日输入目标权重，T+1 撮合。初始净值 1，末日为 2026 年 12 月 23 日。")
    for ax, tag, title in zip(axes, ["_D10", "_VW"], ["等权", "流通市值加权"]):
        grid(ax, title)
        for k, color in zip(MODELS, COLORS):
            ax.plot(pd.to_datetime(nav.index), nav[k+tag], color=color, lw=1.45, label=k)
        ax.plot(pd.to_datetime(nav.index), nav["000300.XSHG"], color="#687781", lw=1.3, ls="--", label="沪深 300")
        ax.legend(ncol=2, loc="upper left", fontsize=9)
        ax.margins(x=.01)
    images.append(save(fig, prop, "fig1_models_nav_ew_vs_vw.png"))

    fig, axes, prop = canvas("交易成本与目标换手", "无交易费对照仍含红利税。年化拖累为两组复合年化收益率之差，双边换手不含首次建仓。", 2, 2)
    x = np.arange(len(MODELS))
    for ax, suffix, title in zip(axes[0], ["_D10", "_VW"], ["等权年化收益", "流通市值加权年化收益"]):
        frame = fees.loc[[m+suffix for m in MODELS]]
        grid(ax, title)
        for i, (field, label) in enumerate([("gross", "无交易费"), ("net", "扣费")]):
            ax.bar(x+(i-.5)*.36, frame[field], .35, color=["#a8c4d7", INK][i], label=label)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    for ax, field, title in zip(axes[1], ["annual_pp", "turnover"], ["年化拖累（百分点）", "日均双边目标换手率"]):
        grid(ax, title)
        for i, (tag, label) in enumerate([("_D10", "等权"), ("_VW", "流通市值加权")]):
            ax.bar(x+(i-.5)*.36, fees.loc[[m+tag for m in MODELS], field], .35, color=COLORS[i], label=label)
        if field == "turnover":
            ax.yaxis.set_major_formatter(PercentFormatter(1))
    for ax in axes.flat:
        ax.set_xticks(x, MODELS)
        ax.legend(ncol=2, fontsize=9, loc="upper left")
        ax.margins(y=.3)
    images.append(save(fig, prop, "fig2_gross_vs_net_and_turnover.png"))

    fig, (ax, right), prop = canvas("哪些特征影响样本外预测", "119 个完整收益月。按三个模型的平均名次排序，颜色与数值展示各模型正向 R² 降幅中的占比。")
    fig.subplots_adjust(left=.215, wspace=.32)
    matrix = vip[VIP].head(15)*100
    ax.imshow(matrix, cmap="Blues", aspect="auto", vmin=0)
    ax.set_xticks(range(3), VIP)
    ax.set_yticks(range(15), vip["label"].head(15), fontsize=10)
    for (i, j), value in np.ndenumerate(matrix.to_numpy()):
        ax.text(j, i, f"{value:.1f}%", ha="center", va="center", color="white" if value > matrix.max().max()*.56 else INK)
    ax.set_title("跨模型前 15 项", pad=10, loc="left")
    base = np.zeros(3)
    for color, (k, row) in zip(COLORS, families[VIP].iterrows()):
        right.bar(VIP, row, bottom=base, color=color, label=k, width=.65)
        for j, value in enumerate(row):
            if value >= .05:
                right.text(j, base[j]+value/2, f"{value:.1%}", color="white", ha="center", va="center")
        base += row.to_numpy()
    right.set_ylim(0, 1.16)
    right.legend(ncol=2, loc="upper center")
    right.yaxis.set_major_formatter(PercentFormatter(1))
    right.set_title("四类特征占比", pad=10, loc="left")
    images.append(save(fig, prop, "fig3_feature_importance_heatmap.png"))

    fig, axes, prop = canvas("量价与财务特征的边际贡献", "各特征集分别验证选参。预测指标统计至 2026 年 11 月，最高预测组扣费收益统计至 2026 年 12 月 23 日。", 2, 2)
    for ax, field, title in zip(axes.flat, ["R2", "RankIC", "EW_cagr", "VW_cagr"],
                                ["零基准样本外 R²", "月均 RankIC", "等权年化收益", "流通市值加权年化收益"]):
        grid(ax, title)
        x = np.arange(2)
        for i, (tag, label) in enumerate([("_PV", "量价 46 项"), ("_FIN", "财务 26 项"), ("", "全部 72 项")]):
            v = comparison.loc[[m+tag for m in VIP[:2]], field]
            ax.bar(x+(i-1)*.23, v, .22, color=COLORS[i], label=label)
        ax.set_xticks(x, VIP[:2])
        ax.axhline(0, color="#526c7d", lw=.7)
        if field != "RankIC":
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        low, high = ax.get_ylim()
        ax.set_ylim(low, high + .27*(high-low))
        ax.legend(ncol=3, fontsize=9, loc="upper left")
    images.append(save(fig, prop, "fig4_ablation_pv_vs_fin.png"))
    return images
