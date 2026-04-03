"""
绘图示例脚本：
从 BGMM-NND 的 nncata 结果中绘制两幅横排子图。

左图：全部事件的 meta 直方图，并绘制参考竖线。
右图：使用 lg_T_ / lg_R_ 绘制对应的 T*-R* 分布图，并绘制参考斜线。
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde


def compute_auto_reference(nn_cata: pd.DataFrame) -> float:
    """自动参考值：触发型与背景型 meta 中位数的中点。"""
    triggered = nn_cata.loc[nn_cata["type"] == 0, "meta"]
    background = nn_cata.loc[nn_cata["type"] != 0, "meta"]
    if len(triggered) == 0 or len(background) == 0:
        return float(np.nanmedian(nn_cata["meta"].iloc[1:]))
    return 0.5 * (float(triggered.median()) + float(background.median()))


def resolve_reference(nn_cata: pd.DataFrame, reference_value: float | None, reference_offset: float) -> float:
    auto_reference = compute_auto_reference(nn_cata)
    if reference_value is not None:
        return reference_value
    return auto_reference + reference_offset


def plot_meta_hist(
    ax: plt.Axes,
    nn_cata: pd.DataFrame,
    reference: float,
    bins: np.ndarray,
) -> None:
    meta = nn_cata["meta"].iloc[1:].to_numpy()
    hist, bin_edges = np.histogram(meta, bins=bins)
    hist = hist / len(nn_cata)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    ax.bar(bin_centers, hist, width=np.diff(bin_edges), align="center", color="#2c7bb6", edgecolor="#2c7bb6")
    ax.axvline(reference, color="red", linestyle="--", linewidth=1.2)
    ax.text(
        0.04,
        0.92,
        "All",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#cccccc"},
    )
    ax.set_xlabel(r"$\eta^{*}$")
    ax.set_ylabel("Frequency")
    ax.set_xticks([-6, -4, -2, 0])
    ax.set_xticklabels([r"$10^{-6}$", r"$10^{-4}$", r"$10^{-2}$", r"$10^{0}$"])


def plot_tr_panel(
    ax: plt.Axes,
    nn_cata: pd.DataFrame,
    reference: float,
    factor_scale: float = 1.0,
    point_size: float = 6.0,
    xlim: tuple[float, float] = (-7.0, 3.5),
    ylim: tuple[float, float] = (-6.0, 4.0),
) -> None:
    x = nn_cata["lg_T_"].iloc[1:].to_numpy()
    y = nn_cata["lg_R_"].iloc[1:].to_numpy()
    xy = np.vstack([x, y])
    kde = gaussian_kde(xy)
    z = gaussian_kde(xy, bw_method=kde.factor / factor_scale)(xy)
    idx = z.argsort()

    ax.scatter(x[idx], y[idx], c=z[idx], s=point_size, cmap="Spectral_r", linewidths=0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"Rescaled Time, $T^{*}$")
    ax.set_ylabel(r"Rescaled Distance, $R^{*}$")
    ax.set_xticks([-7, -2, 3])
    ax.set_xticklabels([r"$10^{-7}$", r"$10^{-2}$", r"$10^{3}$"])
    ax.set_yticks([-6, -1, 4])
    ax.set_yticklabels([r"$10^{-6}$", r"$10^{-1}$", r"$10^{4}$"])

    lxlim, hxlim = xlim
    lylim, hylim = ylim
    ax.plot([lxlim, reference - lylim], [reference - lxlim, lylim], color="red", linestyle="--", linewidth=1.2)
    ax.set_xlim(lxlim, hxlim)
    ax.set_ylim(lylim, hylim)


def build_figure(
    nn_cata: pd.DataFrame,
    reference_value: float | None,
    reference_offset: float,
    output_path: Path | None,
    factor_scale: float,
    point_size: float,
) -> Path | None:
    reference = resolve_reference(nn_cata, reference_value, reference_offset)
    bins = np.linspace(-10, 1, 30)

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6), dpi=200, constrained_layout=True)
    plot_meta_hist(axes[0], nn_cata, reference, bins)
    plot_tr_panel(axes[1], nn_cata, reference, factor_scale=factor_scale, point_size=point_size)

    axes[0].text(0.5, 1.04, "(a)", transform=axes[0].transAxes, ha="center", va="bottom")
    axes[1].text(0.5, 1.04, "(b)", transform=axes[1].transAxes, ha="center", va="bottom")

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, bbox_inches="tight")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="绘制 BGMM-NND 两联示例图：meta 直方图 + lg_T_/lg_R_ 分布图。"
    )
    parser.add_argument("nncata_csv", help="输入的 *_nncata.csv 文件路径。")
    parser.add_argument("--output", help="输出图片路径，例如 outputs/example_eta_tr_panels.png。")
    parser.add_argument(
        "--reference-value",
        type=float,
        default=None,
        help="手动指定参考线值。若不提供，则使用自动参考值。",
    )
    parser.add_argument(
        "--reference-offset",
        type=float,
        default=0.0,
        help="在自动参考值基础上加减一个偏移量。",
    )
    parser.add_argument(
        "--factor-scale",
        type=float,
        default=1.0,
        help="右图核密度平滑缩放系数。值越大，局部结构通常越细。",
    )
    parser.add_argument(
        "--point-size",
        type=float,
        default=6.0,
        help="右图散点大小。",
    )
    args = parser.parse_args()

    nn_cata = pd.read_csv(args.nncata_csv)
    output_path = Path(args.output) if args.output else None
    build_figure(
        nn_cata,
        args.reference_value,
        args.reference_offset,
        output_path,
        factor_scale=args.factor_scale,
        point_size=args.point_size,
    )

    if output_path is None:
        plt.show()
    else:
        plt.close("all")
        print(f"saved: {output_path}")


if __name__ == "__main__":
    main()
