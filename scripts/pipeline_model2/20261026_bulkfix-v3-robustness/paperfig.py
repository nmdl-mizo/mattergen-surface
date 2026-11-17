#!/usr/bin/env python3
"""paperfig.py — 出版品質の図の共通スタイル・保存ユーティリティ（matplotlibのみ依存）。

使い方:
    from paperfig import setup_style, save_fig, OKABE_ITO, COL_1, COL_2
    setup_style()
    fig, ax = plt.subplots(figsize=(COL_1, COL_1 * 0.75))
    ...
    save_fig(fig, "epa_hist", "figures")        # -> figures/epa_hist.png のみ
    save_fig(fig, "fig3", "figures", pdf=True)  # 投稿用ベクタが要るときだけPDFも
"""
import os

import matplotlib as mpl
import matplotlib.pyplot as plt

# ---- カラム幅 [inch]（1 inch = 25.4 mm）----
COL_1 = 86.0 / 25.4    # 単段 86 mm
COL_2 = 178.0 / 25.4   # 二段 178 mm

# ---- Okabe-Ito カラーブラインドセーフパレット ----
# 色覚多様性でも識別可能な8色（順に使えば安全）
OKABE_ITO = [
    "#000000",  # black
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#009E73",  # bluish green
    "#F0E442",  # yellow
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#CC79A7",  # reddish purple
]


def setup_style():
    """rcParamsを出版品質基準で一括設定する。

    - フォント: 本文 7-9 pt 相当（軸ラベル9pt・目盛7pt）
    - 線・目盛を細めにし、余白を締める
    - パレットをOkabe-Itoに置換（デフォルトのtab10は色覚非安全）
    """
    mpl.rcParams.update({
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "font.family": "sans-serif",
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "lines.linewidth": 1.0,
        "lines.markersize": 3.0,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,   # TrueTypeを埋め込み（Type3回避＝多くの投稿系で必須）
        "ps.fonttype": 42,
        "axes.prop_cycle": mpl.cycler(color=OKABE_ITO),
    })


def save_fig(fig, name, outdir=".", pdf=False):
    """図をPNG（ラスタ）で保存する。PDFは既定で出さない。

    既定がPNGのみである理由: 日常の確認・文書貼付にはPNGで足り、
    PDFを常時併産するとディスクを二重に消費するため（2026-09-16 ユーザー指示）。
    投稿用のベクタが必要な図でのみ pdf=True を明示する。
    戻り値: (pdf_path or None, png_path)
    """
    os.makedirs(outdir, exist_ok=True)
    png = os.path.join(outdir, f"{name}.png")
    fig.savefig(png, dpi=600)
    pdf_path = None
    if pdf:
        pdf_path = os.path.join(outdir, f"{name}.pdf")
        fig.savefig(pdf_path)
    return pdf_path, png
