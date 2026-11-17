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

__version__ = "1.1.0"   # 1.1.0: save_fig が PNG/PDF にメタデータを書く。setup_style は bbox=standard＋constrained layout（paper-pipeline の check_figs が検査）

# ---- カラム幅 [inch]（1 inch = 25.4 mm）----
COL_1 = 86.0 / 25.4    # 単段 86 mm
COL_2 = 178.0 / 25.4   # 二段 178 mm

# ---- ポスター用の図幅 [inch]（A0 縦 3 列の場合。conference-poster スキルの template と同値）----
POSTER_W1 = 240.0 / 25.4   # 1 列（列幅 約 253.7 mm から左右 padding 2x7 mm を引いた値）
POSTER_W2 = 505.0 / 25.4   # 2 列跨ぎ

PROFILES = ("paper", "poster")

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


def setup_style(profile="paper"):
    """rcParamsを出版品質基準で一括設定する。

    profile="paper"（既定）: 従来どおり（論文図）。引数なしの呼び出しは改修前と完全同一。
    profile="poster": 学会ポスター用（A0 を 1.5〜2 m で読む。図内文字 22 pt 以上・線を太く）。
    未知の profile は ValueError（黙って paper にフォールバックしない）。

    - フォント: 本文 7-9 pt 相当（軸ラベル9pt・目盛7pt）
    - 線・目盛を細めにし、余白を締める
    - パレットをOkabe-Itoに置換（デフォルトのtab10は色覚非安全）
    """
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}; expected one of {PROFILES}")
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
        # 1.1.0: tight は余白を削って PNG の物理幅を figsize より小さくする（paper-pipeline G4 が幅を検査する）。
        # standard + constrained layout で、物理幅を figsize どおりに保ったまま軸ラベルのはみ出しを防ぐ。
        "savefig.bbox": "standard",
        "figure.constrained_layout.use": True,
        "pdf.fonttype": 42,   # TrueTypeを埋め込み（Type3回避＝多くの投稿系で必須）
        "ps.fonttype": 42,
        "axes.prop_cycle": mpl.cycler(color=OKABE_ITO),
    })
    if profile == "poster":
        mpl.rcParams.update({
            "font.size": 24,
            "axes.titlesize": 28,
            "axes.labelsize": 26,
            "xtick.labelsize": 22,
            "ytick.labelsize": 22,
            "legend.fontsize": 22,
            "axes.linewidth": 1.5,
            "lines.linewidth": 2.5,
            "lines.markersize": 8,
            "figure.dpi": 100,
            "savefig.dpi": 300,
            "svg.fonttype": "none",   # 図内文字を SVG の <text> として残す（conference-poster が文字サイズ・禁止語を検査する）
            "pdf.fonttype": 42,
            "axes.prop_cycle": mpl.cycler(color=OKABE_ITO),
        })


def save_fig(fig, name, outdir=".", pdf=False, svg=False, dpi=None):
    """図をPNG（ラスタ）で保存する。PDFは既定で出さない。

    既定がPNGのみである理由: 日常の確認・文書貼付にはPNGで足り、
    PDFを常時併産するとディスクを二重に消費するため（2026-09-16 ユーザー指示）。
    投稿用のベクタが必要な図でのみ pdf=True を明示する。
    svg=True のとき outdir/name.svg も出す（ポスター用。戻り値には含めない＝既存の
    `a, b = save_fig(...)` を壊さないため。パスは規約どおり outdir/<name>.svg）。
    dpi=None のとき従来どおり 600（ポスターでは呼び出し側が 300 を渡す）。
    戻り値: (pdf_path or None, png_path)
    """
    os.makedirs(outdir, exist_ok=True)
    png = os.path.join(outdir, f"{name}.png")
    # Software タグ: paper-pipeline/check_figs.py (G3) が「paperfig.save_fig を通った図か」を判定する
    fig.savefig(png, dpi=600 if dpi is None else dpi, metadata={
        "Software": f"paperfig {__version__}",
        "paperfig_width_in": f"{fig.get_size_inches()[0]:.4f}",
    })
    pdf_path = None
    if pdf:
        pdf_path = os.path.join(outdir, f"{name}.pdf")
        fig.savefig(pdf_path, metadata={"Creator": f"paperfig {__version__}"})
    if svg:
        fig.savefig(os.path.join(outdir, f"{name}.svg"), metadata={"Creator": f"paperfig {__version__}"})
    return pdf_path, png
