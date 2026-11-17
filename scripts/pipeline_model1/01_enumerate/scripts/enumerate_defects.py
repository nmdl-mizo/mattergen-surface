#!/usr/bin/env python3
"""
CIFファイルをスーパーセルに変換し、表面欠陥（空孔/adatom）構造を網羅列挙するスクリプト。

移植元: ${PROJECT_ROOT}/surface-db/script/MakeStructure/MakeSurface_new.py
移植先: pt-surface-model-for-paper 01_enumerate（Stage 1）
移植時の変更（docs/design/13_stage1_enumerate_stage2_dedup.md 準拠）:
- 冒頭のハードコード定数群を argparse + pipeline.yaml 注入に置換（旧C1の温床除去、D5）
- ASYMMETRIC_ONLY ロジックを追加し、--mode sym/asym を統合スクリプトで切替可能にした
- ENUM_CREATE_STRUCTURES = True を強制（構造ファイルを必ず出力）
- 末尾に列挙台帳CSV（filename, facet, mode, n_vac, n_ad, n_atoms）の出力を追加
- OppositeSide（サブサーフェス空孔）関連コードは元々存在しないことを確認済み（D10）。
  欠陥導入は最表面の原子層のみに限定される既存ロジックをそのまま踏襲する。

処理概要:
- 入力CIFを読み込み、セル定数・原子座標を取得
- 指定サイズでスーパーセルを構築
- （任意）C軸方向に真空層を付与
- 表面原子をZ最小層から識別し、空孔候補（表面原子）の座標を表示
- 原子層（XYパターン）を識別
- 上端の表面が底面（層1）のXYパターンと一致するまで上端層を削除（両端で同一の面に合わせる）
- （任意）表面空孔を生成（random/labels/個数・割合）し、空孔座標を保持 → 表面・層を再識別
- 最近接原子間距離を算出
- 吸着サイト（top/hollow/bridge）を生成（周期境界を考慮）。空孔直上のtopは除外
- （任意）adatomを所定個数だけランダム選定（adatom間距離 ≥ 係数×最近接距離）
- （任意）両端同一化: 底面の空孔パターンを上端にも適用し、adatomは表面基準のΔzで上端にミラー配置（z_top + (z_bottom − z_site)）
- 吸着サイト一覧をTXTに出力
- 吸着原子を指定元素（またはauto）で配置したCIFを出力（ファイル名に元素を付加）
- 最終構造（コメント付き）をCIFに保存

使用方法:
    python enumerate_defects.py --config ../../config/pipeline.yaml --facet 111 --mode sym
"""

import argparse
import sys
import os
import re
import csv
import math
import numpy as np
import yaml
from pathlib import Path
from pymatgen.core import Lattice, Structure
from pymatgen.io.cif import CifWriter

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# =============================================================================
# 設定セクション - CLI引数 + pipeline.yaml から実行時に注入される
# =============================================================================
# 以下はモジュールロード時のプレースホルダ値。実際の値は parse_args() で読んだ
# --config/--facet/--mode を元に main() 冒頭で globals() に上書きされる
# （D5: 全パラメータをyaml注入に統一。CLIデフォルト値は持たない）。

# 入力CIFファイルのパス
INPUT_CIF_FILE = None

# スーパーセルのサイズ (nx, ny, nz)
SUPERCELL_SIZE = None

# 出力CIFファイルのパス（Noneの場合は自動生成）
OUTPUT_CIF_FILE = None

# 出力ディレクトリ
OUTPUT_DIR = None

# デバッグ出力（詳細ログ）を抑制するフラグ
DEBUG_VERBOSE = False
# 重複統計を各組合せごとに詳細表示するか（Falseなら最後に総計のみ）
PRINT_DUP_STATS_PER_COMBO = False
# グラフベース署名を各候補構造ごとに出力するかどうか
PRINT_GRAPH_SIGNATURES = False
# グラフベース署名をファイルに保存するかどうか
SAVE_GRAPH_SIGNATURES_TO_FILE = False

def debug_print(*args, **kwargs):
    if DEBUG_VERBOSE:
        print(*args, **kwargs)

# 真空層の設定
VACUUM_LAYER = True  # 真空層を挿入するかどうか
VACUUM_THICKNESS = 10.0  # 真空層の厚さ（Å）- 両端に追加される

# 表面原子識別の設定
IDENTIFY_SURFACE = True  # 表面原子を識別するかどうか
SURFACE_THRESHOLD = 0.1  # 表面原子識別の閾値（分数座標）- 現在は使用されていません
# どちら側の表面を対象とするか: 'bottom' または 'top'
SURFACE_SIDE = "top"

# 原子層識別の設定
IDENTIFY_LAYERS = True  # 原子層を識別するかどうか
LAYER_TOLERANCE = 1e-6  # 原子層識別の許容誤差

# 吸着サイト生成の設定
GENERATE_ADSORPTION_SITES = True  # 吸着サイトを生成するかどうか
ADSORBATE_ELEMENT = "Pt"  # 吸着原子の元素記号。"auto" の場合は入力CIFの原子種を採用
ADATOM_COUNT = 2  # 追加するadatomの個数（0なら追加しない）
ADATOM_MIN_DISTANCE_FACTOR = None  # adatom同士の最小距離しきい値 = factor * 最近接距離(nn_distance)
MIRROR_SURFACE_STATE_BOTH_SIDES = False  # 空孔・adatom を両端に反映するか否か（両端を同一化する）

# 候補構造の制約設定
# True の場合、候補構造は「adatom個数 == 空孔個数」に限定（列挙・統計の両方で適用、mode=symに対応）
ENFORCE_EQUAL_ADATOM_AND_VACANCY = True
# True の場合、候補構造は「adatom個数 != 空孔個数」に限定（mode=asymに対応。ENFORCE_EQUAL...と排他）
ASYMMETRIC_ONLY = False

# 網羅的生成の設定（ほぼ重複なく）
ENUMERATE_SURFACE_STATES = True  # Trueにすると、空孔0..VACANCY_COUNT、adatom 0..ADATOM_COUNT を網羅的に生成
ENUM_MAX_VACANCY_COMB_PER_K = 100000  # 各空孔個数kあたりの最大組合せ数（上限）- 網羅的生成のため増加
ENUM_MAX_ADATOM_COMB_PER_K = 500000  # 各adatom個数kあたりの最大組合せ数（上限）- 網羅的生成のため増加
ENUM_DEDUP_DIGITS = 3  # 重複判定の丸め桁（分数座標）
ENUM_CREATE_STRUCTURES = True # 常にTrue固定（構造ファイルを必ず出力。移植時の変更点）
ENUM_SHOW_STATISTICS = True  # True: 各候補構造の数と総数を出力

# まとめTXT出力の設定
OUTPUT_SITE_SUMMARY_TXT = True  # 吸着サイト/表面原子などのサマリーTXTを出力するか
OUTPUT_DUPLICATION_STATS_TXT = True  # 重複削除統計をTXTファイルに出力するか

# コマンドライン引数を優先するかどうか（旧sys.argv経由の起動は本移植版では使わない）
USE_COMMAND_LINE_ARGS = False

# 表面空孔（vacancy）生成の設定
CREATE_SURFACE_VACANCIES = True  # 表面原子の一部を空孔にする
VACANCY_MODE = "enumeration"  # "labels" または "enumeration"（網羅的生成）
VACANCY_COUNT = 2  # 網羅的生成時の最大空孔個数（0..VACANCY_COUNTの範囲で生成）
VACANCY_LABELS = []  # ラベルで明示指定する場合（例: ["Pt1", "Pt5"]）

# =============================================================================
# 設定セクション終了
# =============================================================================


def parse_args():
    parser = argparse.ArgumentParser(
        description="Stage 1: enumerate Pt surface defect (vacancy/adatom) structures"
    )
    parser.add_argument("--config", required=True, help="pipeline.yaml path")
    parser.add_argument("--facet", required=True, type=int, choices=[111, 100, 110])
    parser.add_argument("--mode", required=True, choices=["sym", "asym"])
    return parser.parse_args()


def load_config(config_path):
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        sys.exit(f"ERROR: config not found: {path}")
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        sys.exit(f"ERROR: {path} did not parse to a mapping.")
    return config


def inject_config(args):
    """Load pipeline.yaml and overwrite the module-level parameter globals.

    Design reference: docs/design/13_stage1_enumerate_stage2_dedup.md
    (Stage 1 移植方針 a. グローバル定数をCLI引数化)
    """
    config = load_config(args.config)
    enum_cfg = config["enumerate"]

    g = globals()
    g["INPUT_CIF_FILE"] = str(PROJECT_ROOT / config["paths"]["base_cifs"][str(args.facet)])
    g["SUPERCELL_SIZE"] = tuple(enum_cfg["supercell"])
    g["OUTPUT_DIR"] = str(PROJECT_ROOT / "01_enumerate" / "output" / f"{args.facet}_{args.mode}")
    g["ADATOM_MIN_DISTANCE_FACTOR"] = enum_cfg["adatom_min_dist_factor"]
    g["VACANCY_COUNT"] = enum_cfg["vacancy_range"][1]
    g["ADATOM_COUNT"] = enum_cfg["adatom_range"][1]

    if args.mode == "sym":
        g["ENFORCE_EQUAL_ADATOM_AND_VACANCY"] = True
        g["ASYMMETRIC_ONLY"] = False
    else:  # asym
        g["ENFORCE_EQUAL_ADATOM_AND_VACANCY"] = False
        g["ASYMMETRIC_ONLY"] = True

    # 移植時の変更点: 構造ファイルの出力を常に強制する
    g["ENUM_CREATE_STRUCTURES"] = True

    return config


def read_cif_file(filename):
    """CIFファイルを読み込み、構造情報を抽出"""
    with open(filename, 'r') as f:
        content = f.read()
    
    # セルパラメータを抽出
    cell_a = float(re.search(r'_cell_length_a\s+([\d.]+)', content).group(1))
    cell_b = float(re.search(r'_cell_length_b\s+([\d.]+)', content).group(1))
    cell_c = float(re.search(r'_cell_length_c\s+([\d.]+)', content).group(1))
    cell_alpha = float(re.search(r'_cell_angle_alpha\s+([\d.]+)', content).group(1))
    cell_beta = float(re.search(r'_cell_angle_beta\s+([\d.]+)', content).group(1))
    cell_gamma = float(re.search(r'_cell_angle_gamma\s+([\d.]+)', content).group(1))
    
    # 原子座標を抽出
    atoms = []
    lines = content.split('\n')
    in_atom_section = False
    
    for line in lines:
        line = line.strip()
        if line.startswith('_atom_site_type_symbol'):
            in_atom_section = True
            continue
        elif in_atom_section and line and not line.startswith('_'):
            parts = line.split()
            if len(parts) >= 7:
                atom_type = parts[0]
                atom_label = parts[1]
                fract_x = float(parts[3])
                fract_y = float(parts[4])
                fract_z = float(parts[5])
                occupancy = float(parts[6])
                atoms.append({
                    'type': atom_type,
                    'label': atom_label,
                    'x': fract_x,
                    'y': fract_y,
                    'z': fract_z,
                    'occupancy': occupancy
                })
            elif not parts:  # 空行で原子セクション終了
                break
    
    return {
        'cell_a': cell_a,
        'cell_b': cell_b,
        'cell_c': cell_c,
        'cell_alpha': cell_alpha,
        'cell_beta': cell_beta,
        'cell_gamma': cell_gamma,
        'atoms': atoms,
        'content': content
    }

def create_supercell(cif_data, nx, ny, nz):
    """スーパーセルを作成"""
    # 新しいセルパラメータ
    new_cell_a = cif_data['cell_a'] * nx
    new_cell_b = cif_data['cell_b'] * ny
    new_cell_c = cif_data['cell_c'] * nz
    
    # 新しい原子座標を生成
    new_atoms = []
    atom_id = 1
    
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                for atom in cif_data['atoms']:
                    new_x = (atom['x'] + i) / nx
                    new_y = (atom['y'] + j) / ny
                    new_z = (atom['z'] + k) / nz
                    
                    # 座標を0-1の範囲に正規化
                    new_x = new_x % 1.0
                    new_y = new_y % 1.0
                    new_z = new_z % 1.0
                    
                    new_atoms.append({
                        'type': atom['type'],
                        'label': f"{atom['type']}{atom_id}",
                        'x': new_x,
                        'y': new_y,
                        'z': new_z,
                        'occupancy': atom['occupancy']
                    })
                    atom_id += 1
    
    return {
        'cell_a': new_cell_a,
        'cell_b': new_cell_b,
        'cell_c': new_cell_c,
        'cell_alpha': cif_data['cell_alpha'],
        'cell_beta': cif_data['cell_beta'],
        'cell_gamma': cif_data['cell_gamma'],
        'atoms': new_atoms
    }

def add_vacuum_layer(cif_data, vacuum_thickness):
    """C軸方向の両端に真空層を追加"""
    # 新しいセルパラメータ（C軸方向に真空層を追加）
    new_cell_c = cif_data['cell_c'] + 2 * vacuum_thickness
    
    # 原子座標を調整（真空層分だけ中央に移動）
    new_atoms = []
    for atom in cif_data['atoms']:
        # Z座標を真空層分だけ調整（0.5を中心として拡張）
        # 元の座標を0-1の範囲で正規化し、真空層分のオフセットを追加
        adjusted_z = (atom['z'] - 0.5) * (cif_data['cell_c'] / new_cell_c) + 0.5
        
        new_atoms.append({
            'type': atom['type'],
            'label': atom['label'],
            'x': atom['x'],
            'y': atom['y'],
            'z': adjusted_z,
            'occupancy': atom['occupancy']
        })
    
    return {
        'cell_a': cif_data['cell_a'],
        'cell_b': cif_data['cell_b'],
        'cell_c': new_cell_c,
        'cell_alpha': cif_data['cell_alpha'],
        'cell_beta': cif_data['cell_beta'],
        'cell_gamma': cif_data['cell_gamma'],
        'atoms': new_atoms
    }

def recenter_atoms_with_vacuum(cif_data, vacuum_thickness, layer_tolerance=1e-6):
    """原子層を削除した後、原子を中央に配置し直して両端に等しい真空層を確保する
    
    引数:
        cif_data: 層削除後の構造データ
        vacuum_thickness: 両端に追加する真空層の厚さ（Å）
        layer_tolerance: 層識別の許容誤差
    
    戻り値:
        原子を中央に配置し直した構造データ
    """
    atoms = cif_data['atoms']
    if not atoms:
        return cif_data
    
    # 現在の原子のZ座標範囲を取得（分数座標）
    min_z = min(a['z'] for a in atoms)
    max_z = max(a['z'] for a in atoms)
    current_thickness_frac = max_z - min_z
    
    # 実距離での厚さを計算
    current_cell_c = cif_data['cell_c']
    current_thickness_real = current_thickness_frac * current_cell_c
    
    # 新しいセルパラメータ（両端に真空層を追加）
    new_cell_c = current_thickness_real + 2 * vacuum_thickness
    
    # 原子を中央に配置し直す（実距離ベースで計算）
    new_atoms = []
    for atom in atoms:
        # 現在のZ座標を実距離に変換
        current_z_real = atom['z'] * current_cell_c
        
        # 実距離での正規化（0-1の範囲）
        normalized_z_real = (current_z_real - (min_z * current_cell_c)) / current_thickness_real
        
        # 新しいセルでの実距離での位置
        new_z_real = normalized_z_real * current_thickness_real + vacuum_thickness
        
        # 分数座標に変換
        adjusted_z = new_z_real / new_cell_c
        
        new_atoms.append({
            'type': atom['type'],
            'label': atom['label'],
            'x': atom['x'],
            'y': atom['y'],
            'z': adjusted_z,
            'occupancy': atom['occupancy']
        })
    
    result = {
        'cell_a': cif_data['cell_a'],
        'cell_b': cif_data['cell_b'],
        'cell_c': new_cell_c,
        'cell_alpha': cif_data['cell_alpha'],
        'cell_beta': cif_data['cell_beta'],
        'cell_gamma': cif_data['cell_gamma'],
        'atoms': new_atoms,
        'vacancy_positions': cif_data.get('vacancy_positions', [])
    }
    
    # 既存のキーを保持（layer_info, surface_atoms, bulk_atoms など）
    for key in ['layer_info', 'surface_atoms', 'bulk_atoms', 'total_layers', 'unique_z_values', 'pattern_groups', 'surface_z_range']:
        if key in cif_data:
            result[key] = cif_data[key]
    
    # layer_infoが存在する場合、Z座標を更新
    if 'layer_info' in result:
        for layer_num, layer_info in result['layer_info'].items():
            # 層のZ座標を新しいセルパラメータに合わせて調整（実距離ベース）
            old_z = layer_info['z_coordinate']
            old_z_real = old_z * current_cell_c
            normalized_z_real = (old_z_real - (min_z * current_cell_c)) / current_thickness_real
            new_z_real = normalized_z_real * current_thickness_real + vacuum_thickness
            layer_info['z_coordinate'] = new_z_real / new_cell_c
    
    # surface_z_rangeも更新
    if 'surface_z_range' in result:
        old_min_z, old_max_z = result['surface_z_range']
        old_min_z_real = old_min_z * current_cell_c
        old_max_z_real = old_max_z * current_cell_c
        normalized_min_z_real = (old_min_z_real - (min_z * current_cell_c)) / current_thickness_real
        normalized_max_z_real = (old_max_z_real - (min_z * current_cell_c)) / current_thickness_real
        new_min_z_real = normalized_min_z_real * current_thickness_real + vacuum_thickness
        new_max_z_real = normalized_max_z_real * current_thickness_real + vacuum_thickness
        result['surface_z_range'] = (new_min_z_real / new_cell_c, new_max_z_real / new_cell_c)
    
    # unique_z_valuesも更新
    if 'unique_z_values' in result:
        new_unique_z_values = []
        for old_z in result['unique_z_values']:
            old_z_real = old_z * current_cell_c
            normalized_z_real = (old_z_real - (min_z * current_cell_c)) / current_thickness_real
            new_z_real = normalized_z_real * current_thickness_real + vacuum_thickness
            new_unique_z_values.append(new_z_real / new_cell_c)
        result['unique_z_values'] = sorted(new_unique_z_values)
    
    # vacancy_positionsのZ座標も更新
    if 'vacancy_positions' in result:
        for vacancy in result['vacancy_positions']:
            old_z = vacancy['z']
            old_z_real = old_z * current_cell_c
            normalized_z_real = (old_z_real - (min_z * current_cell_c)) / current_thickness_real
            new_z_real = normalized_z_real * current_thickness_real + vacuum_thickness
            vacancy['z'] = new_z_real / new_cell_c
    
    return result

def recenter_structure_and_adsorption(struct_like: dict,
                                      adsorption_like: dict,
                                      vacuum_thickness: float):
    """基板原子と吸着サイト(adatom)を同一の実距離スケールで中央化し、
    両端に指定厚みの真空層（片側厚み）を与える。

    - 入力: struct_like は 'atoms' とセル情報を含む辞書
            adsorption_like は 'adsorption_sites' を含む辞書
    - 出力: (new_struct, new_adsorption) のタプル
    """
    if not struct_like or not struct_like.get('atoms'):
        return struct_like, adsorption_like

    atoms = struct_like['atoms']
    min_z_atoms = min(a['z'] for a in atoms)
    max_z_atoms = max(a['z'] for a in atoms)

    # adatom(吸着サイト)も最外層判定に含める
    min_z_sites = None
    max_z_sites = None
    if adsorption_like and isinstance(adsorption_like.get('adsorption_sites'), dict):
        for t in ['top', 'hollow', 'bridge']:
            for s in (adsorption_like['adsorption_sites'].get(t, []) or []):
                z = float(s.get('z', 0.0))
                min_z_sites = z if min_z_sites is None else min(min_z_sites, z)
                max_z_sites = z if max_z_sites is None else max(max_z_sites, z)

    # 最外層は基板/アダトムのどちらか外側
    min_z = min_z_atoms if min_z_sites is None else min(min_z_atoms, min_z_sites)
    max_z = max_z_atoms if max_z_sites is None else max(max_z_atoms, max_z_sites)
    current_thickness_frac = max_z - min_z
    current_cell_c = float(struct_like.get('cell_c'))
    if current_thickness_frac <= 0 or current_cell_c <= 0:
        return struct_like, adsorption_like

    slab_thickness_real = current_thickness_frac * current_cell_c
    new_cell_c = slab_thickness_real + 2.0 * float(vacuum_thickness)

    def frac_to_new_frac(z_frac: float) -> float:
        z_real = z_frac * current_cell_c
        norm = (z_real - (min_z * current_cell_c)) / slab_thickness_real
        z_real_new = norm * slab_thickness_real + float(vacuum_thickness)
        return z_real_new / new_cell_c

    # 基板原子の再配置
    new_atoms = []
    for a in atoms:
        na = a.copy()
        na['z'] = frac_to_new_frac(a['z'])
        new_atoms.append(na)

    new_struct = dict(struct_like)
    new_struct['atoms'] = new_atoms
    new_struct['cell_c'] = new_cell_c

    # 付随情報の更新（層z, surface_z_range, unique_z_values, vacancy_positions）
    if 'layer_info' in new_struct and isinstance(new_struct['layer_info'], dict):
        for _, linf in new_struct['layer_info'].items():
            linf['z_coordinate'] = frac_to_new_frac(linf.get('z_coordinate', min_z))
    if 'surface_z_range' in new_struct and isinstance(new_struct['surface_z_range'], tuple):
        z0, z1 = new_struct['surface_z_range']
        new_struct['surface_z_range'] = (frac_to_new_frac(z0), frac_to_new_frac(z1))
    if 'unique_z_values' in new_struct and isinstance(new_struct['unique_z_values'], list):
        new_struct['unique_z_values'] = sorted([frac_to_new_frac(z) for z in new_struct['unique_z_values']])
    if 'vacancy_positions' in new_struct and isinstance(new_struct['vacancy_positions'], list):
        for v in new_struct['vacancy_positions']:
            v['z'] = frac_to_new_frac(v['z'])

    # 吸着サイトの再配置
    if not adsorption_like:
        return new_struct, adsorption_like

    new_ads = dict(adsorption_like)
    new_ads['cell_c'] = new_cell_c
    ads_sites = {}
    for t in ['top', 'hollow', 'bridge']:
        lst = (adsorption_like.get('adsorption_sites', {}) or {}).get(t, [])
        new_lst = []
        for s in lst:
            ns = dict(s)
            ns['z'] = frac_to_new_frac(s['z'])
            new_lst.append(ns)
        ads_sites[t] = new_lst
    new_ads['adsorption_sites'] = ads_sites

    return new_struct, new_ads

def identify_surface_atoms(cif_data, surface_threshold=0.1):
    """表面原子を識別（SURFACE_SIDE に応じて下端または上端）"""
    # Z座標でソート
    sorted_atoms = sorted(cif_data['atoms'], key=lambda x: x['z'])
    
    # 対象側のZ座標を取得
    if SURFACE_SIDE == 'top':
        target_z = sorted_atoms[-1]['z'] if sorted_atoms else 0.0
    else:
        target_z = sorted_atoms[0]['z'] if sorted_atoms else 0.0
    
    # 対象Z座標の原子群を特定
    surface_z_values = set()
    for atom in sorted_atoms:
        if abs(atom['z'] - target_z) < 1e-6:  # 浮動小数点の誤差を考慮
            surface_z_values.add(atom['z'])
    
    # 対象Z座標の原子群のみを表面原子として識別
    surface_atoms = []
    bulk_atoms = []
    
    for atom in cif_data['atoms']:
        if abs(atom['z'] - target_z) < 1e-6:
            atom_copy = atom.copy()
            atom_copy['is_surface'] = True
            surface_atoms.append(atom_copy)
        else:
            atom_copy = atom.copy()
            atom_copy['is_surface'] = False
            bulk_atoms.append(atom_copy)
    
    # 結果を統合
    all_atoms = surface_atoms + bulk_atoms
    
    return {
        'cell_a': cif_data['cell_a'],
        'cell_b': cif_data['cell_b'],
        'cell_c': cif_data['cell_c'],
        'cell_alpha': cif_data['cell_alpha'],
        'cell_beta': cif_data['cell_beta'],
        'cell_gamma': cif_data['cell_gamma'],
        'atoms': all_atoms,
        'surface_atoms': surface_atoms,
        'bulk_atoms': bulk_atoms,
        'surface_z_range': (target_z, target_z),
        'vacancy_positions': cif_data.get('vacancy_positions', [])
    }

def identify_surface_atoms_by_side(cif_data, side: str, surface_threshold=0.1):
    """指定された side ('top'|'bottom') に従って表面原子を識別するヘルパー。"""
    original = globals().get('SURFACE_SIDE', 'bottom')
    try:
        globals()['SURFACE_SIDE'] = 'top' if str(side).lower() == 'top' else 'bottom'
        return identify_surface_atoms(cif_data, surface_threshold)
    finally:
        globals()['SURFACE_SIDE'] = original

def print_surface_vacancy_candidates(cif_surface_data):
    """空孔候補となる表面原子（分数座標）の一覧を標準出力に表示"""
    try:
        surface_atoms = cif_surface_data.get('surface_atoms', [])
        if not surface_atoms:
            print("空孔候補: 表面原子が見つかりませんでした")
            return
        print("空孔候補（表面原子）座標一覧: 分数座標 x y z")
        print("# idx  label    x          y          z")
        for idx, atom in enumerate(surface_atoms, 1):
            print(f"{idx:3d}  {atom['label']:<6}  {atom['x']:>10.6f}  {atom['y']:>10.6f}  {atom['z']:>10.6f}")
    except Exception as e:
        print(f"空孔候補一覧の出力中にエラー: {e}")

def identify_atomic_layers(cif_data, layer_tolerance=1e-6):
    """C軸方向の原子層を識別（Pt(111)面では3層で1周期）"""
    # Z座標でソート
    sorted_atoms = sorted(cif_data['atoms'], key=lambda x: x['z'])
    
    # ユニークなZ座標を取得
    unique_z_values = []
    for atom in sorted_atoms:
        z = atom['z']
        # 既存のZ座標と比較して、新しい層かどうかを判定
        is_new_layer = True
        for existing_z in unique_z_values:
            if abs(z - existing_z) < layer_tolerance:
                is_new_layer = False
                break
        if is_new_layer:
            unique_z_values.append(z)
    
    # Z座標でソート
    unique_z_values.sort()
    
    # 3層周期を検出（Pt(111)面の場合）
    # 各層のX,Y座標パターンを分析
    layer_patterns = {}
    for z_value in unique_z_values:
        layer_atoms = [atom for atom in cif_data['atoms'] if abs(atom['z'] - z_value) < layer_tolerance]
        # X,Y座標のパターンを取得
        xy_pattern = []
        for atom in layer_atoms:
            xy_pattern.append((round(atom['x'], 6), round(atom['y'], 6)))
        xy_pattern.sort()
        layer_patterns[z_value] = xy_pattern
    
    # 同じX,Yパターンを持つ層をグループ化
    pattern_groups = {}
    pattern_counter = 1
    
    for z_value in unique_z_values:
        xy_pattern = layer_patterns[z_value]
        pattern_key = tuple(xy_pattern)
        
        if pattern_key not in pattern_groups:
            pattern_groups[pattern_key] = pattern_counter
            pattern_counter += 1
    
    # 各原子に層番号を割り当て
    layered_atoms = []
    layer_info = {}
    
    # 各層番号の最小Z座標を追跡
    layer_min_z = {}
    
    # まず、すべての原子に層番号を割り当て
    for z_value in unique_z_values:
        xy_pattern = layer_patterns[z_value]
        pattern_key = tuple(xy_pattern)
        layer_number = pattern_groups[pattern_key]
        
        # 各層番号の最小Z座標を更新
        if layer_number not in layer_min_z or z_value < layer_min_z[layer_number]:
            layer_min_z[layer_number] = z_value
        
        for atom in cif_data['atoms']:
            if abs(atom['z'] - z_value) < layer_tolerance:
                atom_copy = atom.copy()
                atom_copy['layer_number'] = layer_number  # パターンベースの層番号
                atom_copy['layer_z'] = z_value
                layered_atoms.append(atom_copy)
    
    # 各層番号の情報を構築
    for layer_number in pattern_groups.values():
        layer_atoms = [atom for atom in layered_atoms if atom['layer_number'] == layer_number]
        layer_info[layer_number] = {
            'z_coordinate': layer_min_z[layer_number],  # 最小Z座標を使用
            'atom_count': len(layer_atoms),
            'atoms': layer_atoms,
            'xy_pattern': layer_patterns[layer_min_z[layer_number]]  # 最小Z座標のパターンを使用
        }
    
    return {
        'cell_a': cif_data['cell_a'],
        'cell_b': cif_data['cell_b'],
        'cell_c': cif_data['cell_c'],
        'cell_alpha': cif_data['cell_alpha'],
        'cell_beta': cif_data['cell_beta'],
        'cell_gamma': cif_data['cell_gamma'],
        'atoms': layered_atoms,
        'layer_info': layer_info,
        'total_layers': len(pattern_groups),
        'unique_z_values': unique_z_values,
        'pattern_groups': pattern_groups,
        'vacancy_positions': cif_data.get('vacancy_positions', [])
    }

def trim_top_layers_to_match_bottom(cif_layer_data, layer_tolerance=1e-6, verbose=True):
    """層パターンの整合化トリム。

    - SURFACE_SIDE != 'top'（既定）の場合: 下端パターンに合わせるため、上端層を削除
    - SURFACE_SIDE == 'top' の場合: 上端パターンに合わせるため、下端層を削除

    戻り値は 'atoms' を更新した構造辞書。'layers_removed' に削除層数を含む。
    """
    atoms = list(cif_layer_data['atoms'])
    if not atoms or 'layer_info' not in cif_layer_data or not cif_layer_data['layer_info']:
        return cif_layer_data

    tol = layer_tolerance
    # ターゲット層パターンの決定
    side = globals().get('SURFACE_SIDE', 'bottom')
    if str(side).lower() == 'top':
        # 上端パターンをターゲット
        top_z = max(a['z'] for a in atoms)
        top_layer_number = None
        for a in atoms:
            if abs(a['z'] - top_z) < tol:
                top_layer_number = a.get('layer_number')
                if top_layer_number is not None:
                    break
        if top_layer_number is None:
            return cif_layer_data
        target_pattern = cif_layer_data['layer_info'][top_layer_number]['xy_pattern']
    else:
        # 下端パターンをターゲット
        bottom_z = min(a['z'] for a in atoms)
        bottom_layer_number = None
        for a in atoms:
            if abs(a['z'] - bottom_z) < tol:
                bottom_layer_number = a.get('layer_number')
                if bottom_layer_number is not None:
                    break
        if bottom_layer_number is None:
            return cif_layer_data
        target_pattern = cif_layer_data['layer_info'][bottom_layer_number]['xy_pattern']

    layers_removed = 0
    while True:
        if not atoms:
            break
        if str(side).lower() == 'top':
            # 下端側の層を削除して上端パターンに合わせる
            bottom_z = min(a['z'] for a in atoms)
            bottom_layer_number = None
            for a in atoms:
                if abs(a['z'] - bottom_z) < tol:
                    bottom_layer_number = a.get('layer_number')
                    if bottom_layer_number is not None:
                        break
            if bottom_layer_number is None:
                break
            current_pattern = cif_layer_data['layer_info'][bottom_layer_number]['xy_pattern']
            if current_pattern == target_pattern:
                break
            before = len(atoms)
            atoms = [a for a in atoms if not (abs(a['z'] - bottom_z) < tol)]
            removed = before - len(atoms)
            layers_removed += 1
            if verbose:
                print(f"下端層削除: z≈{bottom_z:.6f}, 原子 {removed} 個")
            if removed == 0:
                break
        else:
            # 上端側の層を削除して下端パターンに合わせる（従来挙動）
            top_z = max(a['z'] for a in atoms)
            top_layer_number = None
            for a in atoms:
                if abs(a['z'] - top_z) < tol:
                    top_layer_number = a.get('layer_number')
                    if top_layer_number is not None:
                        break
            if top_layer_number is None:
                break
            current_pattern = cif_layer_data['layer_info'][top_layer_number]['xy_pattern']
            if current_pattern == target_pattern:
                break
            before = len(atoms)
            atoms = [a for a in atoms if not (abs(a['z'] - top_z) < tol)]
            removed = before - len(atoms)
            layers_removed += 1
            if verbose:
                print(f"上端層削除: z≈{top_z:.6f}, 原子 {removed} 個")
            if removed == 0:
                break

    trimmed = {
        'cell_a': cif_layer_data['cell_a'],
        'cell_b': cif_layer_data['cell_b'],
        'cell_c': cif_layer_data['cell_c'],
        'cell_alpha': cif_layer_data['cell_alpha'],
        'cell_beta': cif_layer_data['cell_beta'],
        'cell_gamma': cif_layer_data['cell_gamma'],
        'atoms': atoms,
        'vacancy_positions': cif_layer_data.get('vacancy_positions', []),
        'layers_removed': layers_removed,
    }
    return trimmed

def apply_vacancy_pattern_to_top_surface(cif_data, tol=1e-6, verbose=True):
    """底面で生じた空孔パターン（vacancy_positions）を上端表面にも適用。

    - 上端表面(top_z近傍)にある原子のうち、vacancy_positions とXYが一致するものを削除
    - 戻り値は 'atoms' を更新した新しい辞書
    """
    vacancy_positions = cif_data.get('vacancy_positions', [])
    if not vacancy_positions:
        return cif_data

    atoms = list(cif_data['atoms'])
    if not atoms:
        return cif_data

    top_z = max(a['z'] for a in atoms)

    def xy_match(ax, ay, bx, by, eps):
        dx = min(abs(ax - bx), 1 - abs(ax - bx))
        dy = min(abs(ay - by), 1 - abs(ay - by))
        return dx < eps and dy < eps

    before = len(atoms)
    kept = []
    removed = []
    for a in atoms:
        if abs(a['z'] - top_z) < tol:
            is_target = False
            for vac in vacancy_positions:
                if xy_match(a['x'] % 1.0, a['y'] % 1.0, vac['x'] % 1.0, vac['y'] % 1.0, tol):
                    is_target = True
                    break
            if is_target:
                removed.append(a)
                continue
        kept.append(a)

    if verbose and removed:
        print(f"上端表面の空孔反映: 原子 {len(removed)} 個を削除（vacancyパターン適用）")

    updated = {
        'cell_a': cif_data['cell_a'],
        'cell_b': cif_data['cell_b'],
        'cell_c': cif_data['cell_c'],
        'cell_alpha': cif_data['cell_alpha'],
        'cell_beta': cif_data['cell_beta'],
        'cell_gamma': cif_data['cell_gamma'],
        'atoms': kept,
        'vacancy_positions': vacancy_positions,
    }
    return updated

def mirror_selected_adatom_sites(selected_sites, cif_data):
    """選定済みadatomサイトを上端側へミラー配置（表面基準で反転）。

    下端表面Zを z_bottom、上端表面Zを z_top とし、
    下端側のadatomの表面からの外向きオフセット Δz = (z_bottom - z_site) を
    上端側では z' = z_top + Δz として反映する。
    """
    if not selected_sites:
        return []
    atoms = cif_data.get('atoms', [])
    if not atoms:
        return []
    z_bottom = min(a['z'] for a in atoms)
    z_top = max(a['z'] for a in atoms)

    mirrored = []
    for site_type, site in selected_sites:
        mirrored_site = site.copy()
        offset = (z_bottom - site['z'])  # 下端表面からの外向きオフセット（分数座標）
        mirrored_site['z'] = (z_top + offset) % 1.0
        mirrored_site['x'] = site['x'] % 1.0
        mirrored_site['y'] = site['y'] % 1.0
        mirrored.append((site_type, mirrored_site))
    return mirrored

def create_surface_vacancies(cif_data,
                             mode="labels",
                             count=0,
                             labels=None):
    """表面原子の一部を空孔にする

    引数:
        cif_data: identify_surface_atoms() 後の辞書（'atoms' に 'is_surface' が含まれていることを推奨）
        mode: 'random', 'labels', または 'enumeration'
        fraction: 表面原子数に対する割合（0.0〜1.0）- enumerationモードでは使用しない
        count: 表面原子から除去する個数（0 の場合は割合やラベルを使用）
        labels: 除去対象の原子ラベルのリスト（mode='labels' の時）
        seed: ランダム選択用シード - enumerationモードでは使用しない

    戻り値:
        原子除去後の新しい構造辞書（'surface_atoms' 等の派生キーは再計算のため含めない）
    """
    if labels is None:
        labels = []

    # 表面原子候補を抽出（SURFACE_SIDE に従って選択）
    atoms = cif_data['atoms']
    if len(atoms) == 0:
        print("警告: 原子が存在しないため空孔生成をスキップします")
        return cif_data
    if SURFACE_SIDE == 'top':
        target_z_value = max(a['z'] for a in atoms)
    else:
        target_z_value = min(a['z'] for a in atoms)
    surface_candidates = [a for a in atoms if abs(a['z'] - target_z_value) < 1e-6]

    if len(surface_candidates) == 0:
        print("警告: 表面原子が検出できないため空孔生成をスキップします")
        return cif_data

    # 除去対象の決定
    removal_labels = set()
    if mode == 'labels' and labels:
        label_set = set(labels)
        for atom in surface_candidates:
            if atom['label'] in label_set:
                removal_labels.add(atom['label'])
        if not removal_labels:
            print("警告: 指定されたラベルが表面に存在しないため空孔生成をスキップします")
            return cif_data
    elif mode == 'enumeration':
        # enumeration モード: 網羅的生成では空孔は作成せず、後で網羅的に生成
        print("情報: enumerationモードでは空孔は網羅的生成で後から作成されます")
        return cif_data
    else:
        # ランダム生成は行わない → 決定論的に先頭から count 件を選択
        population = [atom['label'] for atom in sorted(surface_candidates, key=lambda a: a['label'])]
        count = max(0, min(int(count), len(population)))
        if count <= 0:
            print("情報: 空孔除去数が 0 のため処理をスキップします")
            return cif_data
        removal_labels.update(population[:count])

    # 原子除去を実施
    before_count = len(atoms)
    # 除去対象の原子情報（空孔座標として保持）
    removed_atoms_info = [
        {'label': a['label'], 'x': a['x'], 'y': a['y'], 'z': a['z']}
        for a in atoms if a['label'] in removal_labels
    ]
    new_atoms = [a for a in atoms if a['label'] not in removal_labels]
    removed_count = before_count - len(new_atoms)

    print(f"表面空孔: 除去予定 {len(removal_labels)} 個, 実除去 {removed_count} 個")
    if removed_count > 0:
        # 除去したラベルを表示（最大20件）
        preview = list(removal_labels)[:20]
        print(f"除去ラベル(一部): {preview}{' ...' if len(removal_labels) > 20 else ''}")

    # 派生キーは無効化し、再計算を促す
    cleaned = {
        'cell_a': cif_data['cell_a'],
        'cell_b': cif_data['cell_b'],
        'cell_c': cif_data['cell_c'],
        'cell_alpha': cif_data['cell_alpha'],
        'cell_beta': cif_data['cell_beta'],
        'cell_gamma': cif_data['cell_gamma'],
        'atoms': new_atoms,
        'vacancy_positions': removed_atoms_info
    }

    return cleaned

def merge_duplicate_sites(adsorption_sites, cif_data):
    """重複する吸着サイトを統合"""
    import math
    
    # すべてのサイトを一つのリストにまとめる
    all_sites = []
    for site_type, sites in adsorption_sites.items():
        for site in sites:
            site_copy = site.copy()
            site_copy['original_type'] = site_type
            all_sites.append(site_copy)
    
    # 重複を検出して統合
    merged_sites = []
    tolerance = 0.01  # 分数座標での許容誤差
    
    for site in all_sites:
        is_duplicate = False
        
        for existing_site in merged_sites:
            # 座標の距離を計算
            dx = abs(site['x'] - existing_site['x'])
            dy = abs(site['y'] - existing_site['y'])
            dz = abs(site['z'] - existing_site['z'])
            
            # 周期境界条件を考慮
            dx = min(dx, abs(dx - 1))
            dy = min(dy, abs(dy - 1))
            
            # 重複判定
            if dx < tolerance and dy < tolerance and dz < tolerance:
                is_duplicate = True
                # 既存のサイトにタイプを追加
                if 'merged_types' not in existing_site:
                    existing_site['merged_types'] = [existing_site['original_type']]
                existing_site['merged_types'].append(site['original_type'])
                break
        
        if not is_duplicate:
            merged_sites.append(site)
    
    # 統合されたサイトを元の形式に戻す
    merged_adsorption_sites = {
        'top': [],
        'hollow': [],
        'bridge': []
    }
    
    for site in merged_sites:
        # 優先順位: top > hollow > bridge
        if 'top' in site.get('merged_types', [site['original_type']]):
            final_type = 'top'
        elif 'hollow' in site.get('merged_types', [site['original_type']]):
            final_type = 'hollow'
        else:
            final_type = 'bridge'
        
        # 元のタイプ情報を保持
        site_copy = site.copy()
        site_copy['type'] = final_type
        if 'merged_types' in site_copy:
            # 重複タイプをユニークにしてソート
            unique_types = sorted(list(set(site_copy['merged_types'])))
            site_copy['merged_types'] = unique_types
        
        merged_adsorption_sites[final_type].append(site_copy)
    
    return merged_adsorption_sites

def calculate_cell_vectors(cell_params):
    """セルパラメータから格子ベクトルを計算"""
    a = cell_params['cell_a']
    b = cell_params['cell_b']
    c = cell_params['cell_c']
    alpha = np.radians(cell_params['cell_alpha'])
    beta = np.radians(cell_params['cell_beta'])
    gamma = np.radians(cell_params['cell_gamma'])
    
    # 格子ベクトルを計算
    a_vec = np.array([a, 0, 0])
    b_vec = np.array([b * np.cos(gamma), b * np.sin(gamma), 0])
    
    # cベクトルの計算
    cx = c * np.cos(beta)
    cy = c * (np.cos(alpha) - np.cos(beta) * np.cos(gamma)) / np.sin(gamma)
    cz = c * np.sqrt(1 - np.cos(alpha)**2 - np.cos(beta)**2 - np.cos(gamma)**2 + 
                     2 * np.cos(alpha) * np.cos(beta) * np.cos(gamma)) / np.sin(gamma)
    c_vec = np.array([cx, cy, cz])
    
    return a_vec, b_vec, c_vec

def fractional_to_cartesian(fract_coords, cell_vectors):
    """分数座標を直交座標に変換"""
    a_vec, b_vec, c_vec = cell_vectors
    transformation_matrix = np.column_stack([a_vec, b_vec, c_vec])
    return np.dot(fract_coords, transformation_matrix.T)

def normalize_fractional_coords(x, y, z):
    """分数座標を0-1の範囲に正規化（周期境界条件を考慮）"""
    x_norm = x % 1.0
    y_norm = y % 1.0
    z_norm = z % 1.0
    return x_norm, y_norm, z_norm

def calculate_periodic_distance(x1, y1, x2, y2, cell_a, cell_b, cell_gamma=90.0):
    """周期境界条件を考慮したXY平面での距離を計算（非直交格子対応）"""
    import math
    
    # 分数座標での差分
    dx = x2 - x1
    dy = y2 - y1
    
    # 周期境界条件を考慮して最短距離を計算（符号を保持）
    dx_candidates = [dx, dx + 1, dx - 1]
    dy_candidates = [dy, dy + 1, dy - 1]
    
    dx = min(dx_candidates, key=abs)
    dy = min(dy_candidates, key=abs)
    
    # 非直交格子での距離計算
    # 格子ベクトル: a_vec = [a, 0], b_vec = [b*cos(γ), b*sin(γ)]
    # 距離の2乗 = (dx*a)^2 + (dy*b)^2 + 2*dx*a*dy*b*cos(γ)
    gamma_rad = math.radians(cell_gamma)
    cos_gamma = math.cos(gamma_rad)
    
    real_dx = dx * cell_a
    real_dy = dy * cell_b
    
    # 非直交格子での距離公式
    distance_squared = real_dx**2 + real_dy**2 + 2 * real_dx * real_dy * cos_gamma
    
    return math.sqrt(distance_squared)

def calculate_nearest_neighbor_distance(cif_data, verbose: bool = False):
    """バルクにおけるPt原子の最近接原子間距離を計算（Calc_NearestDistance.pyと同様のアルゴリズム）"""
    import math
    
    # 元の構造の格子定数を取得
    cell_a = cif_data['cell_a']
    cell_b = cif_data['cell_b']
    cell_c = cif_data['cell_c']
    cell_alpha = cif_data['cell_alpha']
    cell_beta = cif_data['cell_beta']
    cell_gamma = cif_data['cell_gamma']
    
    if verbose:
        print(f"格子定数: a={cell_a:.6f}, b={cell_b:.6f}, c={cell_c:.6f} Å")
        print(f"格子角: α={cell_alpha:.6f}°, β={cell_beta:.6f}°, γ={cell_gamma:.6f}°")
    
    # 元の構造の原子座標を直接使用
    original_atoms = []
    for i, atom in enumerate(cif_data['atoms']):
        original_atoms.append({
            'type': atom['type'],
            'label': atom['label'],
            'x': atom['x'],
            'y': atom['y'],
            'z': atom['z'],
            'occupancy': atom['occupancy']
        })
    
    if verbose:
        print(f"元の構造の原子数: {len(original_atoms)}個")
    
    # 格子ベクトルを計算
    cell_vectors = calculate_cell_vectors(cif_data)
    a_vec, b_vec, c_vec = cell_vectors
    
    if verbose:
        print(f"格子ベクトル:")
        print(f"  a_vec: {a_vec}")
        print(f"  b_vec: {b_vec}")
        print(f"  c_vec: {c_vec}")
    
    # 分数座標を直交座標に変換
    fract_coords = np.array([[atom['x'], atom['y'], atom['z']] for atom in original_atoms])
    cartesian_coords = fractional_to_cartesian(fract_coords, cell_vectors)
    
    # すべての原子ペアの距離を計算（周期性を考慮）
    min_distance = float('inf')
    min_distance_pair = None
    min_distance_indices = None
    min_distance_components = None
    
    n_atoms = len(original_atoms)
    
    for i in range(n_atoms):
        for j in range(i + 1, n_atoms):
            # 周期性を考慮して最短距離を探索
            min_pair_distance = float('inf')
            min_components = None
            
            for da in [-1, 0, 1]:
                for db in [-1, 0, 1]:
                    for dc in [-1, 0, 1]:
                        # 周期性による並進
                        translation = da * a_vec + db * b_vec + dc * c_vec
                        diff = cartesian_coords[j] - cartesian_coords[i] + translation
                        distance = np.linalg.norm(diff)
                        
                        if distance < min_pair_distance:
                            min_pair_distance = distance
                            min_components = diff
            
            # 最小距離を更新
            if min_pair_distance < min_distance and min_pair_distance > 1e-6:  # 同一原子を除外
                min_distance = min_pair_distance
                min_distance_pair = (original_atoms[i]['label'], original_atoms[j]['label'])
                min_distance_indices = (i, j)
                min_distance_components = min_components
    
    if verbose:
        print(f"最近接原子ペア: {min_distance_pair[0]} - {min_distance_pair[1]}")
        print(f"最近接原子のインデックス: {min_distance_indices[0]} - {min_distance_indices[1]}")
        print(f"最近接原子の座標 (直交座標):")
        print(f"  原子{min_distance_indices[0]} ({min_distance_pair[0]}): {cartesian_coords[min_distance_indices[0]]}")
        print(f"  原子{min_distance_indices[1]} ({min_distance_pair[1]}): {cartesian_coords[min_distance_indices[1]]}")
        print(f"距離成分 (dx, dy, dz): {min_distance_components}")
        print(f"最近接原子間距離: {min_distance:.6f} Å")
    
    return min_distance

def generate_adsorption_sites(cif_data, layer_data, nn_distance=None):
    """表面に対する吸着原子のサイト候補を生成"""
    import math
    
    # 最近接原子間距離が指定されていない場合は計算
    if nn_distance is None:
        nn_distance = calculate_nearest_neighbor_distance(cif_data)
    
    # 表面層（SURFACE_SIDE に従い下端/上端）を特定
    min_z = float('inf')
    max_z = float('-inf')
    for atom in layer_data['atoms']:
        z = atom['z']
        if z < min_z:
            min_z = z
        if z > max_z:
            max_z = z
    target_z = max_z if (globals().get('SURFACE_SIDE', 'bottom') == 'top') else min_z
    z_sign = +1.0 if (globals().get('SURFACE_SIDE', 'bottom') == 'top') else -1.0

    # 表面層の原子を取得（対象Zの原子群）
    # 隣接セルの表面原子も含めるために、周期境界条件を考慮
    surface_atoms = []
    unique_xy_coords = set()
    
    # まず、基本セル内の表面原子を取得
    for atom in layer_data['atoms']:
        if abs(atom['z'] - target_z) < 1e-6:
            xy_coord = (round(atom['x'], 6), round(atom['y'], 6))
            if xy_coord not in unique_xy_coords:
                unique_xy_coords.add(xy_coord)
                surface_atoms.append(atom)
                debug_print(f"基本セル原子追加: {atom['label']} ({atom['x']:.6f}, {atom['y']:.6f}, {atom['z']:.6f})")
    
    # 隣接セルの表面原子を追加（周期境界条件を考慮）
    debug_print(f"隣接セル追加処理開始: 基本セル原子数 {len(surface_atoms)}個")
    neighbor_count = 0
    
    for atom in layer_data['atoms']:
        if abs(atom['z'] - target_z) < 1e-6:
            debug_print(f"隣接セル処理対象: {atom['label']} ({atom['x']:.6f}, {atom['y']:.6f}, {atom['z']:.6f})")
            # 隣接セルの座標を計算
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    if dx == 0 and dy == 0:  # 基本セルは既に追加済み
                        continue
                    
                    # 隣接セルの座標（正規化前）
                    neighbor_x_raw = atom['x'] + dx
                    neighbor_y_raw = atom['y'] + dy
                    
                    # 隣接セルの原子として追加（元座標のまま保持）
                    neighbor_atom = atom.copy()
                    neighbor_atom['x'] = neighbor_x_raw
                    neighbor_atom['y'] = neighbor_y_raw
                    neighbor_atom['label'] = f"{atom['label']}_neighbor_{dx}_{dy}"
                    surface_atoms.append(neighbor_atom)
                    neighbor_count += 1
                    debug_print(f"隣接セル原子追加: {neighbor_atom['label']} ({neighbor_x_raw:.6f}, {neighbor_y_raw:.6f}, {neighbor_atom['z']:.6f})")
    
    debug_print(f"隣接セル追加処理完了: {neighbor_count}個追加")
    surface_z = target_z
    
    # デバッグ情報
    debug_print(f"最小Z座標: {min_z:.6f}")
    debug_print(f"表面原子数: {len(surface_atoms)}個")
    debug_print(f"最近接原子間距離: {nn_distance:.3f} Å")
    debug_print(f"セルC軸長: {cif_data['cell_c']:.3f} Å")
    debug_print("表面原子の座標:")
    for i, atom in enumerate(surface_atoms[:10]):  # 最初の10個を表示
        debug_print(f"  {i+1}: {atom['label']} ({atom['x']:.6f}, {atom['y']:.6f}, {atom['z']:.6f})")
    if len(surface_atoms) > 10:
        debug_print(f"  ... 他 {len(surface_atoms) - 10} 個")
    debug_print("層情報:")
    for layer_num, layer_info in layer_data['layer_info'].items():
        debug_print(f"  層 {layer_num}: Z座標 {layer_info['z_coordinate']:.6f}")
    
    # 表面層番号を特定（Z座標が最小の層を1として再定義）
    surface_layer = 1
    
    # 吸着サイトの候補を生成
    adsorption_sites = {
        'top': [],
        'hollow': [],
        'bridge': []
    }
    
    # 1. Top sites: 表面原子の直上（上端: +方向、下端: −方向へ外側）
    #   もし空孔がある場合、その直上(top)は除外
    vacancy_positions = layer_data.get('vacancy_positions', [])
    def is_vacancy_xy(x, y, tol=1e-6):
        for vac in vacancy_positions:
            dx = min(abs(x - vac['x']), 1 - abs(x - vac['x']))
            dy = min(abs(y - vac['y']), 1 - abs(y - vac['y']))
            if dx < tol and dy < tol:
                return True
        return False

    for atom in surface_atoms:
        if is_vacancy_xy(atom['x'] % 1.0, atom['y'] % 1.0):
            continue
        # 表面原子の直上、最近接原子間距離分 外側 に配置
        # 実距離で計算してから分数座標に変換（上端は +、下端は −）
        top_z_real = surface_z * cif_data['cell_c'] + z_sign * nn_distance
        top_z = top_z_real / cif_data['cell_c']
        
        # 周期境界条件を考慮して座標を正規化
        top_x, top_y, top_z = normalize_fractional_coords(atom['x'], atom['y'], top_z)
        
        adsorption_sites['top'].append({
            'x': top_x,
            'y': top_y,
            'z': top_z,
            'type': 'top',
            'base_atom': atom['label']
        })
    
    # 2. Hollow sites: 表面とは異なる層のa,b平面座標を使用
    # 層1以外の層の原子のみを使用（層1は表面層）
    
    for layer_num, layer_info in layer_data['layer_info'].items():
        # 層1（表面層）を除外
        if layer_num == 1:
            continue
            
        # 層1以外の層を考慮（各層の代表的な原子のみを使用）
        
        # 各層の代表的な原子を選択（X,Y座標パターンの最初の原子）
        representative_atoms = []
        xy_pattern = layer_info['xy_pattern']
        
        # 各X,Y座標パターンに対して、すべての原子を選択（スーパーセル対応）
        for xy_coord in xy_pattern:
            for atom in layer_data['atoms']:
                if (abs(atom['x'] - xy_coord[0]) < 1e-6 and 
                    abs(atom['y'] - xy_coord[1]) < 1e-6):
                    representative_atoms.append(atom)
                    # 同じX,Y座標パターンの原子をすべて選択（スーパーセル対応）
        
        for atom in representative_atoms:
            # 最近接表面原子との距離を計算
            min_distance = float('inf')
            for surface_atom in surface_atoms:
                # 周期境界条件を考慮したa,b平面での距離を計算
                distance_ab = calculate_periodic_distance(
                    atom['x'], atom['y'], 
                    surface_atom['x'], surface_atom['y'],
                    cif_data['cell_a'], cif_data['cell_b'], cif_data['cell_gamma']
                )
                
                # 三平方の定理でZ座標を計算
                # 総距離 = nn_distance, a,b平面距離 = distance_ab
                # Z距離 = sqrt(nn_distance^2 - distance_ab^2)
                if distance_ab < nn_distance:
                    z_distance = math.sqrt(nn_distance**2 - distance_ab**2)
                    # 上端: 表面より+方向（外側）、下端: 表面より-方向（外側）
                    total_distance = surface_atom['z'] * cif_data['cell_c'] + z_sign * z_distance
                    if total_distance < min_distance:
                        min_distance = total_distance
            
            if min_distance != float('inf'):
                hollow_z = min_distance / cif_data['cell_c']
                
                # 周期境界条件を考慮して座標を正規化
                hollow_x, hollow_y, hollow_z = normalize_fractional_coords(atom['x'], atom['y'], hollow_z)
                
                # デバッグ情報（最初の5個のみ）
                if len(adsorption_sites['hollow']) < 5:
                    debug_print(f"  Hollow site: layer={layer_num}, base_atom=({atom['x']:.3f}, {atom['y']:.3f}), hollow=({hollow_x:.3f}, {hollow_y:.3f}, {hollow_z:.3f})")
                    # 表面原子との距離も表示
                    for surface_atom in surface_atoms:
                        distance_ab = calculate_periodic_distance(
                            hollow_x, hollow_y, 
                            surface_atom['x'], surface_atom['y'],
                            cif_data['cell_a'], cif_data['cell_b'], cif_data['cell_gamma']
                        )
                        debug_print(f"    -> surface_atom({surface_atom['x']:.3f}, {surface_atom['y']:.3f}): distance_ab={distance_ab:.3f}Å")
                
                adsorption_sites['hollow'].append({
                    'x': hollow_x,
                    'y': hollow_y,
                    'z': hollow_z,
                    'type': 'hollow',
                    'base_layer': layer_num
                })
    
    # 3. Bridge sites: 表面原子の中点
    # 表面原子の近接原子を特定し、中点を計算（隣接セルも考慮）
    debug_print(f"Bridge sites生成開始: 表面原子数 {len(surface_atoms)}個")
    bridge_count = 0
    
    for i, atom1 in enumerate(surface_atoms):
        for j, atom2 in enumerate(surface_atoms):
            if i == j:  # 同じ原子はスキップ
                continue
                
            # 周期境界条件を考慮した原子間距離を計算
            distance = calculate_periodic_distance(
                atom1['x'], atom1['y'],
                atom2['x'], atom2['y'],
                cif_data['cell_a'], cif_data['cell_b'], cif_data['cell_gamma']
            )
            
            # 最近接原子の場合のみ中点を計算（より緩い条件）
            if distance <= nn_distance * 1.5:  # 許容誤差を含む
                # calculate_periodic_distanceの結果から最短距離の方向を計算
                # 分数座標での差分
                dx = atom2['x'] - atom1['x']
                dy = atom2['y'] - atom1['y']
                
                # 周期境界条件を考慮して最短距離の方向を決定（calculate_periodic_distanceと同じロジック）
                dx_candidates = [dx, dx + 1, dx - 1]
                dy_candidates = [dy, dy + 1, dy - 1]
                
                dx = min(dx_candidates, key=abs)
                dy = min(dy_candidates, key=abs)
                
                # 中点を計算
                bridge_x = atom1['x'] + dx / 2
                bridge_y = atom1['y'] + dy / 2
                
                # 三平方の定理でZ座標を計算
                # 中点から最近接表面原子までの距離 = distance/2
                # 総距離 = nn_distance, a,b平面距離 = distance/2
                # Z距離 = sqrt(nn_distance^2 - (distance/2)^2)
                if distance/2 < nn_distance:
                    z_distance = math.sqrt(nn_distance**2 - (distance/2)**2)
                    # 上端: 表面より+方向（外側）、下端: 表面より-方向（外側）
                    bridge_z_real = surface_z * cif_data['cell_c'] + z_sign * z_distance
                    bridge_z = bridge_z_real / cif_data['cell_c']
                else:
                    # 距離が大きすぎる場合は単純に最近接原子間距離分 外側 に配置
                    bridge_z_real = surface_z * cif_data['cell_c'] + z_sign * nn_distance
                    bridge_z = bridge_z_real / cif_data['cell_c']
                
                # 周期境界条件を考慮して座標を正規化
                bridge_x, bridge_y, bridge_z = normalize_fractional_coords(bridge_x, bridge_y, bridge_z)
                
                bridge_count += 1
                if bridge_count <= 5:  # 最初の5個のbridge sitesを表示
                    debug_print(f"  Bridge site {bridge_count}: {atom1['label']} - {atom2['label']}, 距離 {distance:.3f}Å, 座標 ({bridge_x:.6f}, {bridge_y:.6f}, {bridge_z:.6f})")
                
                adsorption_sites['bridge'].append({
                    'x': bridge_x,
                    'y': bridge_y,
                    'z': bridge_z,
                    'type': 'bridge',
                    'base_atoms': [atom1['label'], atom2['label']],
                    'distance': distance
                })
    
    debug_print(f"Bridge sites生成完了: {bridge_count}個生成")
    
    # 重複サイトを統合（座標が近い異なるタイプのサイトを統合）
    adsorption_sites = merge_duplicate_sites(adsorption_sites, cif_data)
    
    return {
        'cell_a': cif_data['cell_a'],
        'cell_b': cif_data['cell_b'],
        'cell_c': cif_data['cell_c'],
        'cell_alpha': cif_data['cell_alpha'],
        'cell_beta': cif_data['cell_beta'],
        'cell_gamma': cif_data['cell_gamma'],
        'atoms': cif_data['atoms'],
        'layer_info': layer_data['layer_info'],
        'adsorption_sites': adsorption_sites,
        'nn_distance': nn_distance,
        'surface_layer': surface_layer,
        'vacancy_positions': vacancy_positions
    }

def select_adatom_sites_deterministic(adsorption_data, desired_count, min_factor=0.75):
    """吸着サイトから adatom を決定論的に選定。

    - 優先順: top > hollow > bridge
    - サイトは x,y を丸めた順序で昇順ソート
    - 距離制約: adatom 間の最小距離 >= min_factor * nn_distance
    """
    if desired_count <= 0:
        return []

    nn_distance = adsorption_data['nn_distance']
    threshold = max(0.0, float(min_factor)) * nn_distance

    # 全サイトを決定論的順序へ
    ordered_types = ['top', 'bridge', 'hollow']
    all_sites = []
    for t in ordered_types:
        sites_t = adsorption_data['adsorption_sites'].get(t, [])
        sites_t_sorted = sorted(
            sites_t,
            key=lambda s: (_round_frac(s['x'], 6), _round_frac(s['y'], 6), s['z'])
        )
        for s in sites_t_sorted:
            all_sites.append({'type': t, 'site': s})

    # 空孔直上の top サイトは生成段階で除外済みだが、念のため除去
    vacancy_positions = adsorption_data.get('vacancy_positions', [])
    def is_vacancy_xy(x, y, tol=1e-6):
        for vac in vacancy_positions:
            dx = min(abs(x - vac['x']), 1 - abs(x - vac['x']))
            dy = min(abs(y - vac['y']), 1 - abs(y - vac['y']))
            if dx < tol and dy < tol:
                return True
        return False
    all_sites = [info for info in all_sites if not (info['type'] == 'top' and is_vacancy_xy(info['site']['x'] % 1.0, info['site']['y'] % 1.0))]

    # 距離制約を満たすよう先頭から貪欲選択
    selected = []
    for info in all_sites:
        if len(selected) >= desired_count:
            break
        site = info['site']
        too_close = False
        for sel in selected:
            s2 = sel[1]
            d = calculate_periodic_distance(
                site['x'], site['y'], s2['x'], s2['y'],
                adsorption_data['cell_a'], adsorption_data['cell_b'], adsorption_data['cell_gamma']
            )
            if d < threshold:
                too_close = True
                break
        if not too_close:
            selected.append((info['type'], site))

    if len(selected) < desired_count:
        print(f"adatom選定: 目標 {desired_count} 個に対し {len(selected)} 個のみ選定（距離制約で不足）")

    return selected

def write_cif_file(filename, cif_data, original_content):
    """スーパーセルをCIFファイルとして保存（pymatgen使用）"""
    lattice = Lattice.from_parameters(
        a=float(cif_data['cell_a']),
        b=float(cif_data['cell_b']),
        c=float(cif_data['cell_c']),
        alpha=float(cif_data['cell_alpha']),
        beta=float(cif_data['cell_beta']),
        gamma=float(cif_data['cell_gamma']),
    )
    species = []
    frac_coords = []
    labels = []
    for atom in cif_data['atoms']:
        species.append(atom.get('type', 'X'))
        frac_coords.append([float(atom['x']), float(atom['y']), float(atom['z'])])
        labels.append(str(atom.get('label', '')))
    structure = Structure(lattice, species, frac_coords, site_properties={'label': labels})
    CifWriter(structure, write_site_properties=True).write_file(filename)

def write_cif_with_adsorbate(filename, cif_data, adsorption_data, element_symbol):
    """吸着サイトに指定元素の原子を配置したCIFファイルを生成"""
    with open(filename, 'w') as f:
        # ヘッダー情報
        f.write("# generated using pymatgen\n")
        f.write(f"data_Pt_with_{element_symbol}\n")
        f.write("_symmetry_space_group_name_H-M   'P 1'\n")
        
        # セルパラメータ
        f.write(f"_cell_length_a   {cif_data['cell_a']:.8f}\n")
        f.write(f"_cell_length_b   {cif_data['cell_b']:.8f}\n")
        f.write(f"_cell_length_c   {cif_data['cell_c']:.8f}\n")
        f.write(f"_cell_angle_alpha   {cif_data['cell_alpha']:.8f}\n")
        f.write(f"_cell_angle_beta   {cif_data['cell_beta']:.8f}\n")
        f.write(f"_cell_angle_gamma   {cif_data['cell_gamma']:.8f}\n")
        f.write("_symmetry_Int_Tables_number   1\n")
        f.write(f"_chemical_formula_structural   Pt{element_symbol}\n")
        
        # 酸素原子数を計算
        total_adsorbates = sum(len(sites) for sites in adsorption_data['adsorption_sites'].values())
        total_atoms = len(cif_data['atoms']) + total_adsorbates
        f.write(f"_chemical_formula_sum   Pt{len(cif_data['atoms'])}{element_symbol}{total_adsorbates}\n")
        
        # セル体積を計算（概算）
        cell_volume = cif_data['cell_a'] * cif_data['cell_b'] * cif_data['cell_c']
        f.write(f"_cell_volume   {cell_volume:.8f}\n")
        f.write(f"_cell_formula_units_Z   {total_atoms}\n")
        
        # 吸着サイト情報をコメントとして追加
        f.write(f"# Nearest neighbor distance: {adsorption_data['nn_distance']:.3f} Å\n")
        f.write(f"# Surface layer: {adsorption_data['surface_layer']}\n")
        for site_type, sites in adsorption_data['adsorption_sites'].items():
            f.write(f"# {site_type.capitalize()} sites: {len(sites)}\n")
        
        # 対称性情報
        f.write("loop_\n")
        f.write(" _symmetry_equiv_pos_site_id\n")
        f.write(" _symmetry_equiv_pos_as_xyz\n")
        f.write("  1  'x, y, z'\n")
        
        # 原子座標のヘッダー
        f.write("loop_\n")
        f.write(" _atom_site_type_symbol\n")
        f.write(" _atom_site_label\n")
        f.write(" _atom_site_symmetry_multiplicity\n")
        f.write(" _atom_site_fract_x\n")
        f.write(" _atom_site_fract_y\n")
        f.write(" _atom_site_fract_z\n")
        f.write(" _atom_site_occupancy\n")
        
        # 元の原子を書き込み
        for atom in cif_data['atoms']:
            # 元素記号を取得（labelから抽出またはデフォルトでPt）
            element = 'Pt'  # デフォルト
            if 'element' in atom:
                element = atom['element']
            elif 'type' in atom:
                element = atom['type']
            elif atom['label'].startswith('Pt'):
                element = 'Pt'
            
            f.write(f" {element}  {atom['label']:<4}  1  {atom['x']:>10.6f}  {atom['y']:>10.6f}  {atom['z']:>10.6f}  1.0\n")
        
        # 吸着原子を追加
        # 元の原子のラベルを取得して重複を避ける
        existing_labels = {atom['label'] for atom in cif_data['atoms']}
        ads_counter = 1
        for site_type, sites in adsorption_data['adsorption_sites'].items():
            for site in sites:
                # 重複しないラベルを生成（吸着原子は明確に区別するため接頭辞を使用）
                while True:
                    ads_label = f"{element_symbol}_ads_{ads_counter}"
                    if ads_label not in existing_labels:
                        existing_labels.add(ads_label)
                        break
                    ads_counter += 1
                f.write(f" {element_symbol}  {ads_label:<8}  1  {site['x']:>10.6f}  {site['y']:>10.6f}  {site['z']:>10.6f}  1.0  # {site_type.upper()} SITE\n")
                ads_counter += 1

def write_adsorption_sites_txt(filename, adsorption_data, selected_sites=None, mirrored_selected_sites=None):
    """吸着サイト/表面原子/空孔/選定adatomの情報をtxtファイルとして保存"""
    with open(filename, 'w') as f:
        f.write("# 吸着サイト座標情報\n")
        f.write(f"# 生成日時: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"# 最近接原子間距離: {adsorption_data['nn_distance']:.3f} Å\n")
        f.write(f"# 表面層: 層 {adsorption_data['surface_layer']}\n")
        f.write(f"# セルパラメータ: a={adsorption_data['cell_a']:.3f}, b={adsorption_data['cell_b']:.3f}, c={adsorption_data['cell_c']:.3f} Å\n")
        f.write("\n")

        # 表面原子一覧（最小Zの層）
        try:
            atoms = adsorption_data.get('atoms', [])
            if atoms:
                min_z = min(a['z'] for a in atoms)
                surface_atoms = [a for a in atoms if abs(a['z'] - min_z) < 1e-6]
                f.write(f"# 表面原子一覧（{len(surface_atoms)}個）\n")
                f.write("# label | x(frac) | y(frac) | z(frac)\n")
                for a in surface_atoms:
                    f.write(f"{a['label']:<8} | {a['x']:8.6f} | {a['y']:8.6f} | {a['z']:8.6f}\n")
                f.write("\n")
        except Exception:
            pass

        # 空孔一覧
        vacs = adsorption_data.get('vacancy_positions', []) or []
        f.write(f"# 空孔(VACANCY)一覧（{len(vacs)}個）\n")
        f.write("# label | x(frac) | y(frac) | z(frac)\n")
        for v in vacs:
            lbl = v.get('label', '-')
            f.write(f"{lbl:<8} | {v['x']:8.6f} | {v['y']:8.6f} | {v['z']:8.6f}\n")
        f.write("\n")
        
        # 各サイトタイプ（全候補）の情報を出力
        for site_type, sites in adsorption_data['adsorption_sites'].items():
            f.write(f"# {site_type.upper()} SITES ({len(sites)}個)\n")
            f.write("# サイト番号 | X座標(分数) | Y座標(分数) | Z座標(分数) | X座標(Å) | Y座標(Å) | Z座標(Å) | 追加情報\n")
            f.write("-" * 100 + "\n")
            
            for i, site in enumerate(sites, 1):
                # 分数座標を実座標に変換
                x_angstrom = site['x'] * adsorption_data['cell_a']
                y_angstrom = site['y'] * adsorption_data['cell_b']
                z_angstrom = site['z'] * adsorption_data['cell_c']
                
                # 追加情報を生成
                extra_info = ""
                if site_type == 'top':
                    extra_info = f"base_atom={site['base_atom']}"
                elif site_type == 'hollow':
                    extra_info = f"base_layer={site['base_layer']}"
                elif site_type == 'bridge':
                    extra_info = f"base_atoms={site['base_atoms'][0]}-{site['base_atoms'][1]}, distance={site['distance']:.3f}Å"
                
                # 統合されたサイトの場合は追加情報を表示
                if 'merged_types' in site and len(site['merged_types']) > 1:
                    extra_info += f" (merged: {', '.join(site['merged_types'])})"
                
                f.write(f"{i:3d} | {site['x']:10.6f} | {site['y']:10.6f} | {site['z']:10.6f} | {x_angstrom:8.3f} | {y_angstrom:8.3f} | {z_angstrom:8.3f} | {extra_info}\n")
            
            f.write("\n")
        
        # 選定されたadatom一覧（必要に応じて）
        if selected_sites:
            f.write("# 選定adatom一覧\n")
            f.write("# idx | type | x(frac) | y(frac) | z(frac) | notes\n")
            for i, (stype, s) in enumerate(selected_sites, 1):
                note = ''
                if stype == 'top':
                    note = f"base_atom={s.get('base_atom','')}"
                elif stype == 'hollow':
                    note = f"base_layer={s.get('base_layer','')}"
                elif stype == 'bridge':
                    ba = s.get('base_atoms', ['',''])
                    note = f"base_atoms={ba[0]}-{ba[1]}"
                f.write(f"{i:3d} | {stype:<6} | {s['x']:8.6f} | {s['y']:8.6f} | {s['z']:8.6f} | {note}\n")
            f.write("\n")

        if mirrored_selected_sites:
            f.write("# ミラー配置adatom一覧（上端側）\n")
            f.write("# idx | type | x(frac) | y(frac) | z(frac)\n")
            for i, (stype, s) in enumerate(mirrored_selected_sites, 1):
                f.write(f"{i:3d} | {stype:<6} | {s['x']:8.6f} | {s['y']:8.6f} | {s['z']:8.6f}\n")
            f.write("\n")

        # 統計情報
        f.write("# 統計情報\n")
        f.write("-" * 50 + "\n")
        total_sites = sum(len(sites) for sites in adsorption_data['adsorption_sites'].values())
        f.write(f"総吸着サイト数: {total_sites}\n")
        for site_type, sites in adsorption_data['adsorption_sites'].items():
            f.write(f"{site_type.capitalize()} sites: {len(sites)}個\n")
        
        # 統合されたサイトの統計
        merged_count = 0
        for sites in adsorption_data['adsorption_sites'].values():
            for site in sites:
                if 'merged_types' in site and len(site['merged_types']) > 1:
                    merged_count += 1
        
        if merged_count > 0:
            f.write(f"統合されたサイト: {merged_count}個\n")
        
        # 座標範囲
        f.write("\n# 座標範囲\n")
        f.write("-" * 50 + "\n")
        all_sites = []
        for sites in adsorption_data['adsorption_sites'].values():
            all_sites.extend(sites)
        
        if all_sites:
            x_coords = [site['x'] for site in all_sites]
            y_coords = [site['y'] for site in all_sites]
            z_coords = [site['z'] for site in all_sites]
            
            f.write(f"X座標範囲: {min(x_coords):.6f} - {max(x_coords):.6f}\n")
            f.write(f"Y座標範囲: {min(y_coords):.6f} - {max(y_coords):.6f}\n")
            f.write(f"Z座標範囲: {min(z_coords):.6f} - {max(z_coords):.6f}\n")

def write_structure_annotation_txt(filename: str,
                                   struct_like: dict,
                                   adsorption_like: dict = None,
                                   layer_like: dict = None,
                                   element_adsorbate: str = None):
    """候補構造に対して、原子ごとの分類(SURFACE/BULK)・adatom(top/hollow/bridge)・層位置を整理してTXT出力する。

    引数:
        filename: 出力パス
        struct_like: 'atoms' とセル情報を含む辞書（候補構造の基板）
        adsorption_like: 'adsorption_sites' を含む辞書（adatom位置情報）。省略可
        layer_like: 'layer_info' を含む辞書（層情報）。省略時は struct_like から推定を試みる
        element_adsorbate: 吸着元素記号（表示用）。省略可
    """
    try:
        atoms = struct_like.get('atoms', []) or []
        cell_a = struct_like.get('cell_a')
        cell_b = struct_like.get('cell_b')
        cell_c = struct_like.get('cell_c')
        cell_alpha = struct_like.get('cell_alpha')
        cell_beta = struct_like.get('cell_beta')
        cell_gamma = struct_like.get('cell_gamma')

        # 層情報の決定
        layers_data = (layer_like or {})
        if not layers_data.get('layer_info') and struct_like.get('layer_info'):
            layers_data = struct_like

        # 表面/バルク分類のため最小Z・最大Zを取得（真空層ありの両端表面対応）
        min_z = None
        max_z = None
        if atoms:
            min_z = min(a['z'] for a in atoms)
            max_z = max(a['z'] for a in atoms)
        z_tol = 1e-6

        # adatom情報の収集
        ad_sites = {'top': [], 'hollow': [], 'bridge': []}
        if adsorption_like and isinstance(adsorption_like.get('adsorption_sites'), dict):
            for t in ['top', 'hollow', 'bridge']:
                for s in adsorption_like['adsorption_sites'].get(t, []) or []:
                    ad_sites[t].append(s)

        with open(filename, 'w', encoding='utf-8') as f:
            # ヘッダ
            f.write("# 構造注釈レポート\n")
            f.write(f"# 生成日時: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            if element_adsorbate:
                f.write(f"# 吸着元素: {element_adsorbate}\n")
            f.write("\n")

            # セル情報
            if cell_a is not None:
                f.write("# セル情報\n")
                f.write(f"a={cell_a:.6f}, b={cell_b:.6f}, c={cell_c:.6f} (Å)\n")
                f.write(f"alpha={cell_alpha:.3f}, beta={cell_beta:.3f}, gamma={cell_gamma:.3f} (deg)\n\n")

            # 層情報
            if layers_data.get('layer_info'):
                f.write("# 層情報\n")
                info = layers_data['layer_info']
                try:
                    total_layers = len(info)
                except Exception:
                    total_layers = 0
                f.write(f"総層数(パターン基準): {total_layers}\n")
                for lnum, linf in sorted(info.items()):
                    f.write(f"  層 {lnum}: z={linf.get('z_coordinate', 0.0):.6f}, atoms={linf.get('atom_count', 0)}\n")
                f.write("\n")

            # 原子ごとの分類表
            f.write("# 原子分類 (基板)\n")
            f.write("# idx | label | element | x(frac) | y(frac) | z(frac) | class | layer\n")
            for i, a in enumerate(atoms, 1):
                element = a.get('type') or ('Pt' if str(a.get('label','')).startswith('Pt') else '')
                layer_num = a.get('layer_number', '-')
                is_bottom_surface = (min_z is not None and abs(a['z'] - min_z) < z_tol)
                is_top_surface = (max_z is not None and abs(a['z'] - max_z) < z_tol)
                atom_class = 'SURFACE' if (is_bottom_surface or is_top_surface or a.get('is_surface')) else 'BULK'
                f.write(f"{i:4d} | {a.get('label','-'):<8} | {element:<2} | {a['x']:8.6f} | {a['y']:8.6f} | {a['z']:8.6f} | {atom_class:<7} | {layer_num}\n")
            f.write("\n")

            # 空孔（もし保持されていれば）: 下端(min_z)だけでなく上端(max_z)側も記録
            vacs_raw = struct_like.get('vacancy_positions', []) or []
            # 既存の記録をコピーして正規化
            vacs = []
            for v in vacs_raw:
                vacs.append({'label': v.get('label','-'), 'x': float(v['x']) % 1.0, 'y': float(v['y']) % 1.0, 'z': float(v['z'])})
            # 上端側のミラー空孔を合成（同じXYでz=max_z）。既にmax_zに近いzがあれば重複追加しない
            if vacs and max_z is not None:
                for v in vacs_raw:
                    vx = float(v['x']) % 1.0
                    vy = float(v['y']) % 1.0
                    already_has_top = any((abs(vx - vv['x']) < z_tol and abs(vy - vv['y']) < z_tol and abs(vv['z'] - max_z) < z_tol) for vv in vacs)
                    if not already_has_top:
                        vacs.append({'label': (v.get('label') + '_T') if v.get('label') else '-', 'x': vx, 'y': vy, 'z': max_z})
            f.write(f"# 空孔(VACANCY) 記録: {len(vacs)} 件\n")
            if vacs:
                f.write("# label | x(frac) | y(frac) | z(frac)\n")
                for v in vacs:
                    f.write(f"{v.get('label','-'):<8} | {v['x']:8.6f} | {v['y']:8.6f} | {v['z']:8.6f}\n")
            f.write("\n")

            # adatom テーブル
            total_ads = sum(len(ad_sites[t]) for t in ad_sites)
            f.write(f"# adatom(吸着原子) 位置: 合計 {total_ads} 個\n")
            if total_ads > 0:
                f.write("# idx | type | x(frac) | y(frac) | z(frac) | info\n")
                idx = 1
                for t in ['top','hollow','bridge']:
                    for s in ad_sites[t]:
                        info = ''
                        if t == 'top':
                            info = f"base_atom={s.get('base_atom','')}"
                        elif t == 'hollow':
                            info = f"base_layer={s.get('base_layer','')}"
                        elif t == 'bridge':
                            ba = s.get('base_atoms', ['',''])
                            info = f"base_atoms={ba[0]}-{ba[1]}"
                        if s.get('merged_types'):
                            info = (info + ("; " if info else "")) + f"merged={','.join(s['merged_types'])}"
                        f.write(f"{idx:4d} | {t:<6} | {s['x']:8.6f} | {s['y']:8.6f} | {s['z']:8.6f} | {info}\n")
                        idx += 1
            f.write("\n")

            # まとめ
            f.write("# サマリー\n")
            num_surface = sum(1 for a in atoms if ((min_z is not None and abs(a['z'] - min_z) < z_tol) or (max_z is not None and abs(a['z'] - max_z) < z_tol) or a.get('is_surface')))
            f.write(f"基板原子数: {len(atoms)} (SURFACE={num_surface}, BULK={len(atoms)-num_surface})\n")
            f.write(f"adatom数: {total_ads}\n")
    except Exception as e:
        try:
            with open(filename, 'w', encoding='utf-8') as f:
                f.write(f"注釈出力中にエラー: {e}\n")
        except Exception:
            pass

def generate_output_filename(input_cif, nx, ny, nz):
    """出力ファイル名を自動生成"""
    input_path = Path(input_cif)
    stem = input_path.stem
    
    # シンプルな命名: スーパーセルサイズのみ
    suffix = f"_{nx}x{ny}x{nz}.cif"
    return str(Path(OUTPUT_DIR) / f"{stem}{suffix}")

def generate_adsorbate_filename(base_filename, ads_element):
    """吸着原子を含むファイル名を生成"""
    base_path = Path(base_filename)
    stem = base_path.stem
    # シンプルな命名: 元名 + _<元素>.cif
    suffix = f"_{ads_element}.cif"
    return str(base_path.parent / f"{stem}{suffix}")

def show_help():
    """ヘルプメッセージを表示"""
    print("CIFファイルをスーパーセルに変換するスクリプト")
    print()
    print("使用方法:")
    print("1. コマンドライン引数:")
    print("   python MakeSurface.py [input_cif] [nx] [ny] [nz] [output_cif] [adsorbate_element?]")
    print("   例: python MakeSurface.py ../cif/Pt_mp-126_(1_1_1).cif 2 2 1 ../output/out.cif O")
    print("   備考: 吸着原子は省略可。省略時は設定の ADSORBATE_ELEMENT を使用。'auto' の場合は入力CIFから推定")
    print()
    print("2. スクリプト内設定:")
    print("   スクリプト内の設定セクションでパラメータを指定。ADSORBATE_ELEMENT='auto' 以外にすれば吸着原子を明示指定可能")
    print()
    print("3. ヘルプ表示:")
    print("   python MakeSurface.py --help または python MakeSurface.py -h")

def _round_frac(value, digits=3):
    return round(float(value) % 1.0, digits)



def _list_surface_atom_labels_and_coords(surface_data):
    labels = []
    coords = []
    for a in surface_data.get('surface_atoms', []):
        labels.append(a['label'])
        coords.append({'label': a['label'], 'x': a['x'], 'y': a['y'], 'z': a['z']})
    return labels, coords

def _apply_vacancy_labels(struct_data, labels_to_remove):
    atoms = struct_data['atoms']
    removed = [a for a in atoms if a['label'] in set(labels_to_remove)]
    kept = [a for a in atoms if a['label'] not in set(labels_to_remove)]
    updated = {
        'cell_a': struct_data['cell_a'],
        'cell_b': struct_data['cell_b'],
        'cell_c': struct_data['cell_c'],
        'cell_alpha': struct_data['cell_alpha'],
        'cell_beta': struct_data['cell_beta'],
        'cell_gamma': struct_data['cell_gamma'],
        'atoms': kept,
        'vacancy_positions': [{'label': a['label'], 'x': a['x'], 'y': a['y'], 'z': a['z'] } for a in removed],
    }
    return updated

def _build_filtered_adsorption_data(adsorption_data, selected_sites):
    filtered = {
        'cell_a': adsorption_data['cell_a'],
        'cell_b': adsorption_data['cell_b'],
        'cell_c': adsorption_data['cell_c'],
        'cell_alpha': adsorption_data['cell_alpha'],
        'cell_beta': adsorption_data['cell_beta'],
        'cell_gamma': adsorption_data['cell_gamma'],
        'atoms': adsorption_data['atoms'],
        'layer_info': adsorption_data['layer_info'],
        'nn_distance': adsorption_data['nn_distance'],
        'surface_layer': adsorption_data['surface_layer'],
        'vacancy_positions': adsorption_data.get('vacancy_positions', []),
        'adsorption_sites': {'top': [], 'hollow': [], 'bridge': []},
    }
    for stype, site in selected_sites:
        filtered['adsorption_sites'][stype].append(site)
    return filtered

def _min_image_2d(dx: float, dy: float):
    """2Dの分数座標差分に最小イメージ規約を適用して [-0.5,0.5) に折り畳む"""
    if abs(dx) > 0.5:
        dx = dx - math.copysign(1.0, dx)
    if abs(dy) > 0.5:
        dy = dy - math.copysign(1.0, dy)
    return dx, dy

def _collect_surface_context_atoms(struct_like: dict, z_tol: float = 1e-6):
    """基板原子配列から、下端（最小Z）と上端（最大Z）の層を抽出して返す。

    - adatom は含めない（struct_like['atoms'] のみ）
    - 戻り値は [{x,y,z,kind}]（分数座標）で、両端とも kind='SUB'
    """
    atoms = struct_like.get('atoms', [])
    if not atoms:
        return []
    min_z = min(a['z'] for a in atoms)
    max_z = max(a['z'] for a in atoms)
    subs = []
    for a in atoms:
        z = a['z']
        if abs(z - min_z) < z_tol or abs(z - max_z) < z_tol:
            subs.append({'x': a['x'] % 1.0, 'y': a['y'] % 1.0, 'z': z % 1.0, 'kind': 'SUB'})
    return subs

def compute_surface_graph_signature(struct_like: dict,
                                    digits: int = 3,
                                    r_cut_scale: float = 3,
                                    bin_width_scale: float = 0.1):
    """表面原子（基板）+ 空孔 + adatom の相対配置からグラフ不変量シグネチャを作成。

    - 並進・回転（面内）に不変となるよう距離ベースの特徴（次数ヒストグラム、距離ビン）を使用
    - PBC最小イメージで距離を評価
    - ノード種別: 'SUB'（基板表面原子）, 'VAC'（空孔の擬似ノード）, 'AD_top', 'AD_hollow', 'AD_bridge'（adatom）
    - 各サイトタイプ（top/hollow/bridge）内でのみ重複判定を行う
    """
    # 1) ノード集合を作る
    nodes = []  # [{'x','y','z','kind'}]
    nodes.extend(_collect_surface_context_atoms(struct_like))

    # 空孔（擬似ノード）
    for v in struct_like.get('vacancy_positions', []) or []:
        nodes.append({'x': (v['x'] % 1.0), 'y': (v['y'] % 1.0), 'z': (v['z'] % 1.0), 'kind': 'VAC'})

    # adatom（現在の候補に含まれるサイトのみ）: 下端（最小z）側のみ採用
    ads = struct_like.get('adsorption_sites', {}) or {}
    # 下端/上端表面のzを推定（SUBが存在すればそれを利用、無ければadsから推定）
    min_surface_z = None
    max_surface_z = None
    try:
        sub_nodes = [n for n in nodes if n.get('kind') == 'SUB']
        if sub_nodes:
            min_surface_z = min(n['z'] for n in sub_nodes)
            max_surface_z = max(n['z'] for n in sub_nodes)
        else:
            # SUBが無いケースのフォールバック
            all_ads_z = [s.get('z', 0.0) % 1.0 for t in ['top','hollow','bridge'] for s in (ads.get(t, []) or [])]
            if all_ads_z:
                min_surface_z = min(all_ads_z)
                max_surface_z = max(all_ads_z)
    except Exception:
        pass
    z_tol = 1e-6
    
    # 各サイトタイプごとにadatomを追加（サイトタイプ情報を保持）
    for t in ['top', 'hollow', 'bridge']:
        for s in ads.get(t, []) or []:
            z_s = (s['z'] % 1.0)
            # 全 adatom をノード化（下端/上端ミラーは出力前に行われるため双方含まれる）
            nodes.append({
                'x': (s['x'] % 1.0), 
                'y': (s['y'] % 1.0), 
                'z': z_s, 
                'kind': f'AD_{t}'  # サイトタイプを区別
            })

    # BULKノード（バルク原子）を追加: 下端/上端表面原子以外の基板原子
    try:
        all_atoms = struct_like.get('atoms', []) or []
        if all_atoms:
            min_z_all = min(a['z'] for a in all_atoms)
            max_z_all = max(a['z'] for a in all_atoms)
            for a in all_atoms:
                z = a['z'] % 1.0
                is_bottom_surface = (abs(z - (min_z_all % 1.0)) < z_tol)
                is_top_surface = (abs(z - (max_z_all % 1.0)) < z_tol)
                if not is_bottom_surface and not is_top_surface:
                    nodes.append({'x': a['x'] % 1.0, 'y': a['y'] % 1.0, 'z': z, 'kind': 'BULK'})
    except Exception:
        pass

    # ノードが少な過ぎる場合のフォールバック
    if len(nodes) <= 1:
        kind_counts = {}
        for n in nodes:
            kind_counts[n['kind']] = kind_counts.get(n['kind'], 0) + 1
        return ('TRIVIAL', tuple(sorted(kind_counts.items())))

    # 2) 3次元距離の計量（a⃗,b⃗,c⃗ からメトリック行列を構築）
    def _build_3d_metric_and_min_image():
        try:
            cell_params = {
                'cell_a': float(struct_like.get('cell_a')),
                'cell_b': float(struct_like.get('cell_b')),
                'cell_c': float(struct_like.get('cell_c', 1.0)),
                'cell_alpha': float(struct_like.get('cell_alpha', 90.0)),
                'cell_beta': float(struct_like.get('cell_beta', 90.0)),
                'cell_gamma': float(struct_like.get('cell_gamma', 90.0)),
            }
            a_vec, b_vec, c_vec = calculate_cell_vectors(cell_params)
            
            # 3次元メトリック行列を構築
            g11 = float(np.dot(a_vec, a_vec))  # a・a
            g12 = float(np.dot(a_vec, b_vec))  # a・b
            g13 = float(np.dot(a_vec, c_vec))  # a・c
            g22 = float(np.dot(b_vec, b_vec))  # b・b
            g23 = float(np.dot(b_vec, c_vec))  # b・c
            g33 = float(np.dot(c_vec, c_vec))  # c・c
        except Exception:
            # フォールバック（直交近似）
            a = float(struct_like.get('cell_a') or 1.0)
            b = float(struct_like.get('cell_b') or 1.0)
            c = float(struct_like.get('cell_c') or 1.0)
            g11, g12, g13 = a*a, 0.0, 0.0
            g22, g23, g33 = b*b, 0.0, c*c

        def squared_distance_3d_min_image(dx: float, dy: float, dz: float) -> float:
            """3次元の最小イメージ距離（二乗）を返す"""
            best = float('inf')
            # 3次元の周期境界を考慮した並進探索
            for m in (-1.0, 0.0, 1.0):
                for n in (-1.0, 0.0, 1.0):
                    for p in (-1.0, 0.0, 1.0):
                        ux = dx + m
                        uy = dy + n
                        uz = dz + p
                        # 3次元メトリックでの距離計算
                        d2 = (g11*ux*ux + g22*uy*uy + g33*uz*uz + 
                              2.0*g12*ux*uy + 2.0*g13*ux*uz + 2.0*g23*uy*uz)
                        if d2 < best:
                            best = d2
            return best

        return squared_distance_3d_min_image

    squared_distance_3d_min_image = _build_3d_metric_and_min_image()

    # 3) 尺度設定（最近接距離ベース）
    nn = float(struct_like.get('nn_distance', 0.0) or 0.0)
    if nn <= 0:
        # 既知の最近接距離が無い場合は基板原子数に応じたフォールバック
        nn = 1.0
    r_cut = max(0.1, r_cut_scale * nn)
    bin_w = max(0.005, bin_width_scale * nn)

    # 4) グラフ構築（最小イメージで距離 <= r_cut をエッジ）
    degree_hist = {}
    dist_hist = {}

    # 度数初期化
    for n in nodes:
        degree_hist.setdefault(n['kind'], {})

    # すべてのペアを評価
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            ni, nj = nodes[i], nodes[j]
            dx = (nj['x'] - ni['x'])
            dy = (nj['y'] - ni['y'])
            dz = (nj['z'] - ni['z'])
            rij = math.sqrt(squared_distance_3d_min_image(dx, dy, dz))
            if 0 < rij <= r_cut:
                # 次数カウント
                di = degree_hist[ni['kind']].get('d', 0)
                dj = degree_hist[nj['kind']].get('d', 0)
                degree_hist[ni['kind']]['d'] = di + 1
                degree_hist[nj['kind']]['d'] = dj + 1
                # 距離ビン
                pair = tuple(sorted((ni['kind'], nj['kind'])))
                b = int(math.floor(rij / bin_w))
                dist_hist.setdefault(pair, {})
                dist_hist[pair][b] = dist_hist[pair].get(b, 0) + 1

    # 4) シグネチャ化（並進・回転不変：距離ベース）
    degree_tuple = tuple(sorted((k, tuple(sorted(v.items()))) for k, v in degree_hist.items()))
    dist_tuple = tuple(sorted((pair, tuple(sorted(bins.items()))) for pair, bins in dist_hist.items()))
    counts_tuple = tuple(sorted(
        (k, len([1 for n in nodes if n['kind'] == k])) for k in {'SUB','VAC','BULK','AD_top','AD_hollow','AD_bridge'}
    ))
    return ('GRAPH_SIG', counts_tuple, degree_tuple, dist_tuple, bin_w)

def print_graph_signature(graph_sig, k_vac, k_ad, vac_idx, ad_idx, verbose=True, saved_path: str = None, adatom_sites: list = None):
    """グラフベース署名を読みやすい形式で出力する。

    saved_path が与えられた場合は、その保存先パスも併記する。
    adatom_sites が与えられた場合は、adatomのサイトタイプも併記する。
    """
    if not verbose:
        return
    
    header = f"  [署名] k_vac={k_vac}, k_ad={k_ad}, vac_idx={vac_idx}, ad_idx={ad_idx}"
    if saved_path:
        header += f" | saved: {saved_path}"
    print(header)
    
    # adatomサイトタイプの情報を出力
    if adatom_sites and k_ad > 0:
        print(f"    adatomサイトタイプ:")
        for i, (site_type, site) in enumerate(adatom_sites, 1):
            print(f"      adatom{i}: {site_type} (x={site['x']:.3f}, y={site['y']:.3f})")
    
    if graph_sig[0] == 'TRIVIAL':
        print(f"    種別: TRIVIAL")
        print(f"    内容: {graph_sig[1]}")
    elif graph_sig[0] == 'GRAPH_SIG':
        counts_tuple, degree_tuple, dist_tuple, bin_w = graph_sig[1], graph_sig[2], graph_sig[3], graph_sig[4]
        
        print(f"    種別: GRAPH_SIG")
        print(f"    ノード数: {dict(counts_tuple)}")
        
        print(f"    次数分布:")
        for kind, degree_items in degree_tuple:
            print(f"      {kind}: {dict(degree_items)}")
        
        print(f"    距離分布:")
        for pair, bins in dist_tuple:
            print(f"      {pair}: {dict(bins)}")
            # 各ビンの実際の距離範囲を表示
            for bin_idx, count in sorted(bins):
                min_dist = bin_idx * bin_w
                max_dist = (bin_idx + 1) * bin_w
                print(f"        bin {bin_idx}: {count}個 (距離 {min_dist:.3f}-{max_dist:.3f})")
    
    print()  # 空行

def save_graph_signature_to_file(graph_sig, k_vac, k_ad, vac_idx, ad_idx, output_dir, base_stem, adatom_sites: list = None):
    """グラフベース署名をファイルに保存する"""
    if not SAVE_GRAPH_SIGNATURES_TO_FILE:
        return
    
    # ファイル名を生成
    filename = f"{base_stem}_signatures_v{k_vac}_a{k_ad}.txt"
    filepath = Path(output_dir) / filename
    
    # ファイルに追記
    with open(filepath, 'a', encoding='utf-8') as f:
        f.write(f"# 構造: k_vac={k_vac}, k_ad={k_ad}, vac_idx={vac_idx}, ad_idx={ad_idx}\n")
        
        # adatomサイトタイプの情報を出力
        if adatom_sites and k_ad > 0:
            f.write(f"adatomサイトタイプ:\n")
            for i, (site_type, site) in enumerate(adatom_sites, 1):
                f.write(f"  adatom{i}: {site_type} (x={site['x']:.3f}, y={site['y']:.3f})\n")
        
        if graph_sig[0] == 'TRIVIAL':
            f.write(f"種別: TRIVIAL\n")
            f.write(f"内容: {graph_sig[1]}\n")
        elif graph_sig[0] == 'GRAPH_SIG':
            counts_tuple, degree_tuple, dist_tuple, bin_w = graph_sig[1], graph_sig[2], graph_sig[3], graph_sig[4]
            
            f.write(f"種別: GRAPH_SIG\n")
            f.write(f"ノード数: {dict(counts_tuple)}\n")
            
            f.write(f"次数分布:\n")
            for kind, degree_items in degree_tuple:
                f.write(f"  {kind}: {dict(degree_items)}\n")
            
            f.write(f"距離分布:\n")
            for pair, bins in dist_tuple:
                f.write(f"  {pair}: {dict(bins)}\n")
                # 各ビンの実際の距離範囲を表示
                for bin_idx, count in sorted(bins):
                    min_dist = bin_idx * bin_w
                    max_dist = (bin_idx + 1) * bin_w
                    f.write(f"    bin {bin_idx}: {count}個 (距離 {min_dist:.3f}-{max_dist:.3f})\n")
        
        f.write("\n")  # 空行

def save_duplication_stats_to_file(pair_stats, total_saved, total_skipped, output_dir, base_stem, max_vac_count, max_adatom_count):
    """重複削除統計をtxtファイルに保存する"""
    if not OUTPUT_DUPLICATION_STATS_TXT:
        return
    
    # ファイル名を生成
    filename = f"{base_stem}_duplication_stats.txt"
    filepath = Path(output_dir) / filename
    
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write("# 重複削除統計レポート\n")
        f.write(f"# 生成日時: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"# 空孔最大個数: {max_vac_count}\n")
        f.write(f"# adatom最大個数: {max_adatom_count}\n")
        f.write("\n")
        
        # 個数別候補構造・スキップ統計
        f.write("="*60 + "\n")
        f.write("個数別候補構造・スキップ統計\n")
        f.write("="*60 + "\n")
        for kv, ka in sorted(pair_stats.keys()):
            st = pair_stats[(kv, ka)]
            attempted = st['attempted']
            saved = st['saved']
            skipped = st['skipped']
            rate = (skipped / attempted * 100.0) if attempted > 0 else 0.0
            f.write(f"k_vac={kv}, k_ad={ka}: 候補 {attempted}件, 保存 {saved}件, スキップ {skipped}件, スキップ率 {rate:.1f}%\n")
        
        f.write("\n")
        
        # 全体重複削除統計
        f.write("="*60 + "\n")
        f.write("全体重複削除統計\n")
        f.write("="*60 + "\n")
        f.write(f"総保存構造数: {total_saved}個\n")
        f.write(f"総スキップ構造数: {total_skipped}個\n")
        if total_saved + total_skipped > 0:
            f.write(f"全体重複率: {total_skipped/(total_saved+total_skipped)*100:.1f}%\n")
        f.write("="*60 + "\n")
        
        # 詳細統計
        f.write("\n# 詳細統計\n")
        f.write("-"*60 + "\n")
        
        # 空孔個数別統計
        f.write("空孔個数別統計:\n")
        vac_stats = {}
        for (kv, ka), st in pair_stats.items():
            if kv not in vac_stats:
                vac_stats[kv] = {'attempted': 0, 'saved': 0, 'skipped': 0}
            vac_stats[kv]['attempted'] += st['attempted']
            vac_stats[kv]['saved'] += st['saved']
            vac_stats[kv]['skipped'] += st['skipped']
        
        for kv in sorted(vac_stats.keys()):
            st = vac_stats[kv]
            attempted = st['attempted']
            saved = st['saved']
            skipped = st['skipped']
            rate = (skipped / attempted * 100.0) if attempted > 0 else 0.0
            f.write(f"  空孔{kv}個: 候補 {attempted}件, 保存 {saved}件, スキップ {skipped}件, スキップ率 {rate:.1f}%\n")
        
        f.write("\n")
        
        # adatom個数別統計
        f.write("adatom個数別統計:\n")
        ad_stats = {}
        for (kv, ka), st in pair_stats.items():
            if ka not in ad_stats:
                ad_stats[ka] = {'attempted': 0, 'saved': 0, 'skipped': 0}
            ad_stats[ka]['attempted'] += st['attempted']
            ad_stats[ka]['saved'] += st['saved']
            ad_stats[ka]['skipped'] += st['skipped']
        
        for ka in sorted(ad_stats.keys()):
            st = ad_stats[ka]
            attempted = st['attempted']
            saved = st['saved']
            skipped = st['skipped']
            rate = (skipped / attempted * 100.0) if attempted > 0 else 0.0
            f.write(f"  adatom{ka}個: 候補 {attempted}件, 保存 {saved}件, スキップ {skipped}件, スキップ率 {rate:.1f}%\n")
        
        f.write("\n")
        
        # 効率性指標
        f.write("# 効率性指標\n")
        f.write("-"*60 + "\n")
        if total_saved + total_skipped > 0:
            efficiency = (total_saved / (total_saved + total_skipped)) * 100.0
            f.write(f"構造生成効率: {efficiency:.1f}% (保存された構造 / 総候補構造)\n")
            f.write(f"重複検出効率: {total_skipped/(total_saved+total_skipped)*100:.1f}% (スキップされた構造 / 総候補構造)\n")
        
        # 設定情報
        f.write("\n# 設定情報\n")
        f.write("-"*60 + "\n")
        f.write(f"グラフ署名出力: {'有効' if PRINT_GRAPH_SIGNATURES else '無効'}\n")
        f.write(f"グラフ署名ファイル保存: {'有効' if SAVE_GRAPH_SIGNATURES_TO_FILE else '無効'}\n")
        f.write(f"重複統計詳細表示: {'有効' if PRINT_DUP_STATS_PER_COMBO else '無効'}\n")
        f.write(f"デバッグ詳細出力: {'有効' if DEBUG_VERBOSE else '無効'}\n")

def calculate_enumeration_statistics(base_struct_after_trim, max_vac_count, max_adatom_count,
                                     enum_max_vac, enum_max_ads, dedup_digits, verbose=True):
    """網羅的生成の統計情報を計算する"""
    import itertools
    
    # 表面を識別
    surface = identify_surface_atoms_by_side(base_struct_after_trim, 'top', SURFACE_THRESHOLD) if IDENTIFY_SURFACE else base_struct_after_trim
    labels, label_coords = _list_surface_atom_labels_and_coords(surface)
    
    if verbose:
        print(f"統計計算: 表面原子数 {len(labels)}個")
    
    # 空孔組合せの統計
    vacancy_stats = {}
    total_vacancy_combos = 0
    
    for k_vac in range(0, max(0, int(max_vac_count)) + 1):
        if k_vac == 0:
            vacancy_stats[k_vac] = 1  # 空孔0個は1通り
            total_vacancy_combos += 1
        else:
            all_labels_sorted = sorted(labels)
            total_combos = len(list(itertools.combinations(all_labels_sorted, k_vac)))
            limited_combos = min(total_combos, enum_max_vac)
            vacancy_stats[k_vac] = limited_combos
            total_vacancy_combos += limited_combos
            
            if verbose and total_combos > enum_max_vac:
                print(f"  空孔{k_vac}個: 総組合せ {total_combos} → 制限後 {limited_combos}")
    
    # adatom組合せの統計（概算）
    # 実際の吸着サイト数は空孔パターンによって変わるため、最大値を推定
    max_adatom_combos = {}
    total_adatom_combos = 0
    
    for k_ad in range(0, max(0, int(max_adatom_count)) + 1):
        if k_ad == 0:
            max_adatom_combos[k_ad] = 1  # adatom 0個は1通り
            total_adatom_combos += 1
        else:
            # 概算: 表面原子数の2倍程度の吸着サイトがあると仮定
            estimated_sites = len(labels) * 2
            total_combos = len(list(itertools.combinations(range(estimated_sites), k_ad)))
            limited_combos = min(total_combos, enum_max_ads)
            max_adatom_combos[k_ad] = limited_combos
            total_adatom_combos += limited_combos
    
    # 総構造数の概算
    if ENFORCE_EQUAL_ADATOM_AND_VACANCY:
        # k_vac == k_ad のみを合算
        total_structures = 0
        for k in range(0, max(0, int(max_vac_count), int(max_adatom_count)) + 1):
            vac_count = vacancy_stats.get(k, 0)
            ad_count = max_adatom_combos.get(k, 0)
            total_structures += vac_count * ad_count
    else:
        total_structures = total_vacancy_combos * total_adatom_combos
    
    stats = {
        'surface_atoms': len(labels),
        'vacancy_stats': vacancy_stats,
        'total_vacancy_combos': total_vacancy_combos,
        'max_adatom_combos': max_adatom_combos,
        'total_adatom_combos': total_adatom_combos,
        'total_structures_estimate': total_structures,
        'enum_max_vac': enum_max_vac,
        'enum_max_ads': enum_max_ads
    }
    
    return stats

def print_enumeration_statistics(stats):
    """統計情報を出力する"""
    print("\n" + "="*60)
    print("網羅的生成 統計情報")
    print("="*60)
    print(f"表面原子数: {stats['surface_atoms']}個")
    print(f"空孔最大個数: {max(stats['vacancy_stats'].keys())}個")
    print(f"adatom最大個数: {max(stats['max_adatom_combos'].keys())}個")
    print()
    
    print("空孔組合せ統計:")
    print("-" * 30)
    for k_vac, count in stats['vacancy_stats'].items():
        print(f"  空孔{k_vac}個: {count}通り")
    print(f"  空孔組合せ総数: {stats['total_vacancy_combos']}通り")
    print()
    
    print("adatom組合せ統計（概算）:")
    print("-" * 30)
    for k_ad, count in stats['max_adatom_combos'].items():
        print(f"  adatom{k_ad}個: {count}通り（上限）")
    print(f"  adatom組合せ総数: {stats['total_adatom_combos']}通り（上限）")
    print()
    
    print("総構造数概算:")
    print("-" * 30)
    print(f"  最大総構造数: {stats['total_structures_estimate']}個")
    print(f"  制限設定: 空孔{stats['enum_max_vac']}個/種別, adatom{stats['enum_max_ads']}個/種別")
    print()
    
    print("="*60)

def enumerate_surface_states(base_struct_after_trim, output_cif, ads_element,
                             max_vac_count, max_adatom_count,
                             min_distance_factor, enum_max_vac, enum_max_ads, dedup_digits,
                             mirror_both=True, verbose=True, create_structures=True, show_stats=True):
    # 統計情報の計算と表示
    if show_stats:
        stats = calculate_enumeration_statistics(
            base_struct_after_trim, max_vac_count, max_adatom_count,
            enum_max_vac, enum_max_ads, dedup_digits, verbose
        )
        print_enumeration_statistics(stats)
    
    # nn距離は空孔適用に依らず固定として一度だけ計算して使い回す
    nn_base = calculate_nearest_neighbor_distance(base_struct_after_trim, verbose=False)
    
    # 全体の重複削除統計
    total_saved = 0
    total_skipped = 0
    # (k_vac, k_ad) ごとの集計
    pair_stats = {}
    
    # 構造作成しない場合は重複削除統計のみ計算
    if not create_structures:
        if verbose:
            print("重複削除統計を計算中...")
        # 統計出力用の保存先ベースを準備（構造ファイルは生成しない）
        base_stem = Path(output_cif).stem
        candidates_root = Path(OUTPUT_DIR) / base_stem
        statistics_dir = candidates_root / "stats"
        os.makedirs(statistics_dir, exist_ok=True)
        
        # 表面を識別
        surface = identify_surface_atoms_by_side(base_struct_after_trim, 'top', SURFACE_THRESHOLD) if IDENTIFY_SURFACE else base_struct_after_trim
        labels, label_coords = _list_surface_atom_labels_and_coords(surface)
        
        import itertools
        
        # 空孔組合せの生成
        for k_vac in range(0, max(0, int(max_vac_count)) + 1):
            if k_vac == 0:
                vac_combos = [tuple()]
            else:
                all_labels_sorted = sorted(labels)
                combos = list(itertools.combinations(all_labels_sorted, k_vac))
                total = len(combos)
                if total > enum_max_vac:
                    combos = combos[:enum_max_vac]
                vac_combos = combos
            
            if verbose:
                print(f"重複統計: 空孔個数 k={k_vac}, 候補組合せ {len(vac_combos)} 件")
            
            for vac_idx, vac_labels in enumerate(vac_combos, start=1):
                # 構造へ空孔適用
                vac_applied = _apply_vacancy_labels(surface, vac_labels)
                if mirror_both:
                    vac_applied = apply_vacancy_pattern_to_top_surface(vac_applied, tol=LAYER_TOLERANCE, verbose=False)
                
                # 表面・層再識別
                s2 = identify_surface_atoms(vac_applied, SURFACE_THRESHOLD) if IDENTIFY_SURFACE else vac_applied
                l2 = identify_atomic_layers(s2, LAYER_TOLERANCE) if IDENTIFY_LAYERS else s2
                
                # 吸着サイトを生成
                if GENERATE_ADSORPTION_SITES:
                    ads = generate_adsorption_sites(l2, l2, nn_base)
                else:
                    ads = {
                        'cell_a': l2['cell_a'], 'cell_b': l2['cell_b'], 'cell_c': l2['cell_c'],
                        'cell_alpha': l2['cell_alpha'], 'cell_beta': l2['cell_beta'], 'cell_gamma': l2['cell_gamma'],
                        'atoms': l2['atoms'], 'layer_info': l2.get('layer_info', {}), 'adsorption_sites': {'top': [], 'hollow': [], 'bridge': []},
                        'nn_distance': 0.0, 'surface_layer': 1, 'vacancy_positions': l2.get('vacancy_positions', [])
                    }
                
                # adatom組合せの重複統計
                for k_ad in range(0, max(0, int(max_adatom_count)) + 1):
                    if (ENFORCE_EQUAL_ADATOM_AND_VACANCY and (k_ad != k_vac)) or \
                       (ASYMMETRIC_ONLY and (k_ad == k_vac)):
                        # 制約に従い、対象外の組合せは統計のみ計算してスキップ
                        key = (k_vac, k_ad)
                        ps = pair_stats.get(key, {'attempted': 0, 'saved': 0, 'skipped': 0})
                        pair_stats[key] = ps
                        continue
                    if k_ad == 0:
                        ad_combos = [tuple()]
                    else:
                        # サイトを決定論的順序で用意
                        all_sites = []
                        for t in ['top', 'hollow', 'bridge']:
                            sites_t = ads['adsorption_sites'].get(t, [])
                            sites_t_sorted = sorted(
                                sites_t,
                                key=lambda s: (_round_frac(s['x'], dedup_digits), _round_frac(s['y'], dedup_digits), s['z'])
                            )
                            all_sites.extend([(t, s) for s in sites_t_sorted])
                        
                        # adatom組合せを生成（距離制約付き）
                        results = []
                        nn = ads['nn_distance']
                        threshold = max(0.0, float(min_distance_factor)) * nn
                        
                        def ok_with_current(sel, candidate):
                            st, site = candidate
                            for _, s2site in sel:
                                # 周期境界条件を考慮した距離計算
                                d = calculate_periodic_distance(site['x'], site['y'], s2site['x'], s2site['y'], ads['cell_a'], ads['cell_b'], ads['cell_gamma'])
                                if d < threshold:
                                    return False
                            return True
                        
                        def backtrack(start_idx, current):
                            if len(current) == k_ad:
                                results.append(tuple(current))
                                return len(results) >= enum_max_ads
                            for i in range(start_idx, len(all_sites)):
                                cand = all_sites[i]
                                if ok_with_current(current, cand):
                                    current.append(cand)
                                    reached_limit = backtrack(i + 1, current)
                                    current.pop()
                                    if reached_limit:
                                        return True
                            return False
                        
                        backtrack(0, [])
                        ad_combos = results
                    
                    # 重複削除統計を計算（グローバルに surface graph signature を利用）
                    seen_signatures = set()
                    skipped_count = 0
                    saved_count = 0
                    
                    for ad_idx, ad_sel in enumerate(ad_combos, start=1):
                        # 構造データを構築
                        filtered = _build_filtered_adsorption_data(ads, ad_sel)
                        if mirror_both and ad_sel:
                            mirrored = mirror_selected_adatom_sites(ad_sel, l2)
                            for st, site in mirrored:
                                filtered['adsorption_sites'][st].append(site)
                        
                        # 重複判定（graph_sig 単独）
                        graph_sig = compute_surface_graph_signature({
                            'atoms': l2['atoms'],
                            'vacancy_positions': filtered.get('vacancy_positions', []),
                            'adsorption_sites': filtered.get('adsorption_sites', {}),
                            'cell_a': filtered['cell_a'],
                            'cell_b': filtered['cell_b'],
                            'cell_c': l2.get('cell_c', filtered.get('cell_c')),
                            'cell_alpha': l2.get('cell_alpha', filtered.get('cell_alpha')),
                            'cell_beta': l2.get('cell_beta', filtered.get('cell_beta')),
                            'cell_gamma': l2.get('cell_gamma', filtered.get('cell_gamma')),
                            'nn_distance': filtered.get('nn_distance', 0.0),
                        }, digits=dedup_digits)
                        sig = graph_sig
                        
                        # グラフ署名の出力（設定が有効な場合）
                        if PRINT_GRAPH_SIGNATURES:
                            print_graph_signature(graph_sig, k_vac, k_ad, vac_idx, ad_idx, verbose=True, adatom_sites=ad_sel)
                        
                        # グラフ署名のファイル保存（設定が有効な場合）
                        if SAVE_GRAPH_SIGNATURES_TO_FILE:
                            save_graph_signature_to_file(graph_sig, k_vac, k_ad, vac_idx, ad_idx, root_dir, base_stem, adatom_sites=ad_sel)
                        
                        if sig in seen_signatures:
                            skipped_count += 1
                            # デバッグ用: スキップされた構造の署名も出力
                            if PRINT_GRAPH_SIGNATURES:
                                print_graph_signature(graph_sig, k_vac, k_ad, vac_idx, ad_idx, verbose=True, saved_path="[SKIPPED]", adatom_sites=ad_sel)
                        else:
                            seen_signatures.add(sig)
                            saved_count += 1
                    
                    # 個数別の集計を更新
                    key = (k_vac, k_ad)
                    ps = pair_stats.get(key, {'attempted': 0, 'saved': 0, 'skipped': 0})
                    ps['attempted'] += (saved_count + skipped_count)
                    ps['saved'] += saved_count
                    ps['skipped'] += skipped_count
                    pair_stats[key] = ps

                    # 統計を累積
                    total_saved += saved_count
                    total_skipped += skipped_count
                    
                    if verbose and PRINT_DUP_STATS_PER_COMBO and (saved_count > 0 or skipped_count > 0):
                        if skipped_count > 0:
                            print(f"  重複統計: adatom{k_ad}個 - {saved_count}個保存, {skipped_count}個スキップ (重複率: {skipped_count/(saved_count+skipped_count)*100:.1f}%)")
                        else:
                            print(f"  重複統計: adatom{k_ad}個 - {saved_count}個保存, 重複なし")
        
        # 全体の重複削除統計を出力（最後に1回だけ）
        if verbose:
            print("\n" + "-"*60)
            print("個数別候補構造・スキップ統計")
            print("-"*60)
            for kv, ka in sorted(pair_stats.keys()):
                st = pair_stats[(kv, ka)]
                attempted = st['attempted']
                saved = st['saved']
                skipped = st['skipped']
                rate = (skipped / attempted * 100.0) if attempted > 0 else 0.0
                print(f"k_vac={kv}, k_ad={ka}: 候補 {attempted}件, 保存 {saved}件, スキップ {skipped}件, スキップ率 {rate:.1f}%")

            print("\n" + "="*60)
            print("全体重複削除統計")
            print("="*60)
            print(f"総保存構造数: {total_saved}個")
            print(f"総スキップ構造数: {total_skipped}個")
            if total_saved + total_skipped > 0:
                print(f"全体重複率: {total_skipped/(total_saved+total_skipped)*100:.1f}%")
            print("="*60)
        
        # 重複削除統計をtxtファイルに保存
        save_duplication_stats_to_file(pair_stats, total_saved, total_skipped, statistics_dir, base_stem, max_vac_count, max_adatom_count)
        
        print("重複削除統計を完了しました。構造ファイルは作成されません。")
        return
    
    # 0) 出力ディレクトリ階層を準備
    base_stem = Path(output_cif).stem
    # 新しい階層構造: よりシンプルなフォルダ名
    candidates_root = Path(OUTPUT_DIR) / base_stem
    raw_structures_dir = candidates_root / "structure"
    statistics_dir = candidates_root / "stats"
    summary_dir = candidates_root / "summary"
    
    # 基本ディレクトリ構造を作成
    os.makedirs(candidates_root, exist_ok=True)
    os.makedirs(raw_structures_dir, exist_ok=True)
    os.makedirs(statistics_dir, exist_ok=True)
    os.makedirs(summary_dir, exist_ok=True)
    
    # 構造用ディレクトリ
    root_dir = raw_structures_dir / f"vac{int(max_vac_count)}_ad{int(max_adatom_count)}"
    os.makedirs(root_dir, exist_ok=True)
    
    if verbose:
        print(f"候補構造出力ルート: {candidates_root}")
        print(f"  - 生構造: {raw_structures_dir}")
        print(f"  - 統計情報: {statistics_dir}")
        print(f"  - サマリー: {summary_dir}")
    # 1) 表面を識別（vacancyは base_struct に既に反映済み可）
    surface = identify_surface_atoms_by_side(base_struct_after_trim, 'top', SURFACE_THRESHOLD) if IDENTIFY_SURFACE else base_struct_after_trim
    labels, label_coords = _list_surface_atom_labels_and_coords(surface)

    # ユーティリティ: vacancy 組合せのサンプル（0..max_vac_count）
    import itertools

    def sample_vacancy_combinations(k):
        all_labels_sorted = sorted(labels)
        if k == 0:
            return [tuple()]
        combos = list(itertools.combinations(all_labels_sorted, k))
        total = len(combos)
        if total > enum_max_vac:
            if verbose:
                print(f"  注意: 空孔個数 k={k} の組合せは上限 {enum_max_vac} に達したため打ち切り（総数 {total} → {enum_max_vac}）")
            combos = combos[:enum_max_vac]
        return combos

    # 2) 逐次 k_vac と k_ad を走査
    for k_vac in range(0, max(0, int(max_vac_count)) + 1):
        vac_dir = root_dir / f"vac_{k_vac}"
        os.makedirs(vac_dir, exist_ok=True)
        vac_combos = sample_vacancy_combinations(k_vac)
        if verbose:
            print(f"列挙: 空孔個数 k={k_vac}, 候補組合せ {len(vac_combos)} 件")

        for vac_idx, vac_labels in enumerate(vac_combos, start=1):
            # 構造へ空孔適用
            vac_applied = _apply_vacancy_labels(surface, vac_labels)
            # 空孔ミラー（上端へ）
            if mirror_both:
                vac_applied = apply_vacancy_pattern_to_top_surface(vac_applied, tol=LAYER_TOLERANCE, verbose=False)

            # 表面・層再識別
            s2 = identify_surface_atoms_by_side(vac_applied, 'top', SURFACE_THRESHOLD) if IDENTIFY_SURFACE else vac_applied
            l2 = identify_atomic_layers(s2, LAYER_TOLERANCE) if IDENTIFY_LAYERS else s2

            # 最近接距離と吸着サイトを生成
            if GENERATE_ADSORPTION_SITES:
                ads = generate_adsorption_sites(l2, l2, nn_base)
            else:
                ads = {
                    'cell_a': l2['cell_a'], 'cell_b': l2['cell_b'], 'cell_c': l2['cell_c'],
                    'cell_alpha': l2['cell_alpha'], 'cell_beta': l2['cell_beta'], 'cell_gamma': l2['cell_gamma'],
                    'atoms': l2['atoms'], 'layer_info': l2.get('layer_info', {}), 'adsorption_sites': {'top': [], 'hollow': [], 'bridge': []},
                    'nn_distance': 0.0, 'surface_layer': 1, 'vacancy_positions': l2.get('vacancy_positions', [])
                }

            # adatom 組合せ列挙（0..max_adatom_count）
            # サイトを決定論的順序で用意（タイプ優先度: top > bridge > hollow, その後 x,y）
            type_order = {t: i for i, t in enumerate(['top', 'bridge', 'hollow'])}
            all_sites = []
            for t in ['top', 'bridge', 'hollow']:
                sites_t = ads['adsorption_sites'].get(t, [])
                # 丸めた x,y で安定ソート
                sites_t_sorted = sorted(
                    sites_t,
                    key=lambda s: (_round_frac(s['x'], dedup_digits), _round_frac(s['y'], dedup_digits), s['z'])
                )
                all_sites.extend([(t, s) for s in sites_t_sorted])

            def sample_adatom_combinations(k_ad):
                if k_ad == 0:
                    return [tuple()]
                results = []
                nn = ads['nn_distance']
                threshold = max(0.0, float(min_distance_factor)) * nn

                def ok_with_current(sel, candidate):
                    st, site = candidate
                    for _, s2site in sel:
                        # 周期境界条件を考慮した距離計算
                        d = calculate_periodic_distance(site['x'], site['y'], s2site['x'], s2site['y'], ads['cell_a'], ads['cell_b'], ads['cell_gamma'])
                        if d < threshold:
                            return False
                        # 追加: 重複統合されたサイトの座標完全一致チェック
                        if abs(site['x'] - s2site['x']) < 1e-6 and abs(site['y'] - s2site['y']) < 1e-6:
                            return False
                    return True

                def backtrack(start_idx, current):
                    if len(current) == k_ad:
                        results.append(tuple(current))
                        return len(results) >= enum_max_ads
                    for i in range(start_idx, len(all_sites)):
                        cand = all_sites[i]
                        if ok_with_current(current, cand):
                            current.append(cand)
                            reached_limit = backtrack(i + 1, current)
                            current.pop()
                            if reached_limit:
                                return True
                    return False

                backtrack(0, [])
                if verbose and len(results) >= enum_max_ads:
                    print(f"    注意: adatom個数 k={k_ad} の組合せは上限 {enum_max_ads} に達したため打ち切り")
                return results

            for k_ad in range(0, max(0, int(max_adatom_count)) + 1):
                if (ENFORCE_EQUAL_ADATOM_AND_VACANCY and (k_ad != k_vac)) or \
                   (ASYMMETRIC_ONLY and (k_ad == k_vac)):
                    # 制約に従い、対象外の組合せは出力生成をスキップ
                    continue
                ad_dir = vac_dir / f"adatom_{k_ad}"
                cif_dir = ad_dir / 'cif'
                annot_dir = ad_dir / 'annotation'
                os.makedirs(cif_dir, exist_ok=True)
                os.makedirs(annot_dir, exist_ok=True)
                ad_combos = sample_adatom_combinations(k_ad)
                if verbose:
                    print(f"  列挙: adatom個数 k={k_ad}, 候補組合せ {len(ad_combos)} 件")

                seen_signatures = set()
                skipped_count = 0
                saved_count = 0
                for ad_idx, ad_sel in enumerate(ad_combos, start=1):
                    # CIF出力のための adsorption_data を構築
                    filtered = _build_filtered_adsorption_data(ads, ad_sel)
                    # 上端ミラーも合成
                    if mirror_both and ad_sel:
                        mirrored = mirror_selected_adatom_sites(ad_sel, l2)
                        for st, site in mirrored:
                            filtered['adsorption_sites'][st].append(site)

                    # ほぼ重複排除（graph_sig 単独）
                    graph_sig = compute_surface_graph_signature({
                        'atoms': l2['atoms'],
                        'vacancy_positions': filtered.get('vacancy_positions', []),
                        'adsorption_sites': filtered.get('adsorption_sites', {}),
                        'cell_a': filtered['cell_a'],
                        'cell_b': filtered['cell_b'],
                        'cell_c': l2.get('cell_c', filtered.get('cell_c')),
                        'cell_alpha': l2.get('cell_alpha', filtered.get('cell_alpha')),
                        'cell_beta': l2.get('cell_beta', filtered.get('cell_beta')),
                        'cell_gamma': l2.get('cell_gamma', filtered.get('cell_gamma')),
                        'nn_distance': filtered.get('nn_distance', 0.0),
                    }, digits=dedup_digits)
                    sig = graph_sig
                    
                    # グラフ署名のファイル保存（設定が有効な場合）
                    if SAVE_GRAPH_SIGNATURES_TO_FILE:
                        graph_sig_dir = statistics_dir / "graph"
                        os.makedirs(graph_sig_dir, exist_ok=True)
                        save_graph_signature_to_file(graph_sig, k_vac, k_ad, vac_idx, ad_idx, graph_sig_dir, base_stem, adatom_sites=ad_sel)
                    
                    if sig in seen_signatures:
                        skipped_count += 1
                        # デバッグ用: スキップされた構造の署名も出力
                        if PRINT_GRAPH_SIGNATURES:
                            print_graph_signature(graph_sig, k_vac, k_ad, vac_idx, ad_idx, verbose=True, saved_path="[SKIPPED]", adatom_sites=ad_sel)
                        continue
                    seen_signatures.add(sig)
                    saved_count += 1

                    # 真空層（片側厚み指定）を最終直前に適用してから書き出し
                    if VACUUM_LAYER:
                        l2_centered, filtered_centered = recenter_structure_and_adsorption(l2, filtered, VACUUM_THICKNESS)
                    else:
                        l2_centered, filtered_centered = l2, filtered

                    # 書き出し（簡素な命名）
                    suffix = f"_v{int(k_vac)}-{vac_idx:02d}_a{int(k_ad)}-{ad_idx:02d}"
                    file_name = f"{base_stem}{suffix}_{ads_element}.cif"
                    ads_cif_path = cif_dir / file_name
                    write_cif_with_adsorbate(str(ads_cif_path), l2_centered, filtered_centered, ads_element)
                    # グラフ署名の出力（設定が有効な場合）: 保存パスを併記
                    if PRINT_GRAPH_SIGNATURES:
                        print_graph_signature(graph_sig, k_vac, k_ad, vac_idx, ad_idx, verbose=True, saved_path=str(ads_cif_path), adatom_sites=ad_sel)
                    if verbose:
                        print(f"  保存: {ads_cif_path}")

                    # 構造注釈TXTも出力
                    try:
                        annot_path = annot_dir / (ads_cif_path.stem + "_annotation.txt")
                        write_structure_annotation_txt(
                            str(annot_path),
                            struct_like=l2,
                            adsorption_like=filtered,
                            layer_like=l2,
                            element_adsorbate=ads_element,
                        )
                        if verbose:
                            print(f"  注釈: {annot_path}")
                    except Exception as _e:
                        print(f"  注釈出力に失敗: {_e}")
                
                # 重複削除の統計を出力
                if verbose and PRINT_DUP_STATS_PER_COMBO:
                    if skipped_count > 0:
                        print(f"  重複削除: {saved_count}個保存, {skipped_count}個スキップ (重複率: {skipped_count/(saved_count+skipped_count)*100:.1f}%)")
                    else:
                        print(f"  重複削除: {saved_count}個保存, 重複なし")
                
                # 全体統計に加算
                total_saved += saved_count
                total_skipped += skipped_count

                # 個数別の集計を更新
                key = (k_vac, k_ad)
                ps = pair_stats.get(key, {'attempted': 0, 'saved': 0, 'skipped': 0})
                ps['attempted'] += (saved_count + skipped_count)
                ps['saved'] += saved_count
                ps['skipped'] += skipped_count
                pair_stats[key] = ps
    
    # 全体の重複削除統計を出力
    if verbose:
        print("\n" + "-"*60)
        print("個数別候補構造・スキップ統計")
        print("-"*60)
        for kv, ka in sorted(pair_stats.keys()):
            st = pair_stats[(kv, ka)]
            attempted = st['attempted']
            saved = st['saved']
            skipped = st['skipped']
            rate = (skipped / attempted * 100.0) if attempted > 0 else 0.0
            print(f"k_vac={kv}, k_ad={ka}: 候補 {attempted}件, 保存 {saved}件, スキップ {skipped}件, スキップ率 {rate:.1f}%")

        print("\n" + "="*60)
        print("全体重複削除統計")
        print("="*60)
        print(f"総保存構造数: {total_saved}個")
        print(f"総スキップ構造数: {total_skipped}個")
        if total_saved + total_skipped > 0:
            print(f"全体重複率: {total_skipped/(total_saved+total_skipped)*100:.1f}%")
        print("="*60)
    
    # 重複削除統計をtxtファイルに保存
        save_duplication_stats_to_file(pair_stats, total_saved, total_skipped, statistics_dir, base_stem, max_vac_count, max_adatom_count)


_CIF_NAME_RE = re.compile(r"_v(\d+)-(\d+)_a(\d+)-(\d+)_")


def write_enumeration_ledger_csv(output_cif, facet, mode):
    """生成したCIF一覧を列挙台帳CSVとして書き出す。

    列: filename, facet, mode, n_vac, n_ad, n_atoms
    出力先: OUTPUT_DIR/<base_stem>_enumeration_ledger.csv

    移植時の変更点（docs/design/13_stage1_enumerate_stage2_dedup.md Stage1 e.）。
    ファイル名は enumerate_surface_states() の命名規則
    "{base_stem}_v{k_vac}-{vac_idx:02d}_a{k_ad}-{ad_idx:02d}_{ads_element}.cif" に依存する。
    """
    base_stem = Path(output_cif).stem
    candidates_root = Path(OUTPUT_DIR) / base_stem
    raw_structures_dir = candidates_root / "structure"

    rows = []
    for cif_path in sorted(raw_structures_dir.glob("**/cif/*.cif")):
        m = _CIF_NAME_RE.search(cif_path.name)
        if not m:
            debug_print(f"列挙台帳CSV: ファイル名パターン不一致のためスキップ: {cif_path.name}")
            continue
        n_vac, _vac_idx, n_ad, _ad_idx = (int(x) for x in m.groups())
        try:
            struct = Structure.from_file(str(cif_path))
            n_atoms = len(struct)
        except Exception as e:
            print(f"列挙台帳CSV: {cif_path} の読込に失敗しました: {e}")
            continue
        rows.append({
            "filename": cif_path.name,
            "facet": facet,
            "mode": mode,
            "n_vac": n_vac,
            "n_ad": n_ad,
            "n_atoms": n_atoms,
        })

    csv_path = Path(OUTPUT_DIR) / f"{base_stem}_enumeration_ledger.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "facet", "mode", "n_vac", "n_ad", "n_atoms"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"列挙台帳CSVを保存しました: {csv_path} ({len(rows)}件)")
    return csv_path


def main():
    # 移植版: CLI引数は argparse (--config/--facet/--mode) 経由。
    # inject_config() が INPUT_CIF_FILE/SUPERCELL_SIZE/OUTPUT_DIR/
    # ENFORCE_EQUAL_ADATOM_AND_VACANCY/ASYMMETRIC_ONLY 等のモジュールグローバルを
    # 上書き済みの前提で以降の処理を行う（旧sys.argv分岐は廃止）。
    args = parse_args()
    inject_config(args)

    input_cif = INPUT_CIF_FILE
    nx, ny, nz = SUPERCELL_SIZE
    if OUTPUT_CIF_FILE is None:
        output_cif = generate_output_filename(input_cif, nx, ny, nz)
    else:
        output_cif = OUTPUT_CIF_FILE
    print(f"config注入完了: facet={args.facet}, mode={args.mode}")

    # 入力ファイルの存在確認
    if not os.path.exists(input_cif):
        print(f"エラー: 入力ファイル '{input_cif}' が見つかりません。")
        sys.exit(1)
    
    # 出力ディレクトリの作成
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"出力ディレクトリ: {OUTPUT_DIR}")
    
    # 候補構造専用ディレクトリの情報を表示
    base_stem = Path(output_cif).stem
    candidates_root = Path(OUTPUT_DIR) / base_stem
    print(f"候補構造ディレクトリ: {candidates_root}")
    print("  - structure/: 候補構造")
    print("  - stats/: 統計情報")
    print("  - summary/: サマリー・注釈")
    
    print(f"入力ファイル: {input_cif}")
    print(f"スーパーセルサイズ: {nx} x {ny} x {nz}")
    if VACUUM_LAYER:
        print(f"真空層: {VACUUM_THICKNESS} Å (両端)")
    if IDENTIFY_SURFACE:
        print(f"表面原子識別: 閾値 {SURFACE_THRESHOLD} (分数座標)")
    if IDENTIFY_LAYERS:
        print(f"原子層識別: 許容誤差 {LAYER_TOLERANCE}")
    if GENERATE_ADSORPTION_SITES:
        print("吸着サイト生成: 有効")
        print(f"  吸着原子: {ADSORBATE_ELEMENT}")
        print(f"  adatom個数: {ADATOM_COUNT}")
    if ENUMERATE_SURFACE_STATES:
        print("網羅的生成: 有効")
        print(f"  構造作成: {'有効' if ENUM_CREATE_STRUCTURES else '無効'}")
        print(f"  統計表示: {'有効' if ENUM_SHOW_STATISTICS else '無効'}")
        print(f"  空孔制限: {ENUM_MAX_VACANCY_COMB_PER_K}個/種別")
        print(f"  adatom制限: {ENUM_MAX_ADATOM_COMB_PER_K}個/種別")
        print(f"  グラフ署名出力: {'有効' if PRINT_GRAPH_SIGNATURES else '無効'}")
        print(f"  グラフ署名ファイル保存: {'有効' if SAVE_GRAPH_SIGNATURES_TO_FILE else '無効'}")
    print(f"サイトサマリーTXT出力: {'有効' if OUTPUT_SITE_SUMMARY_TXT else '無効'}")
    if CREATE_SURFACE_VACANCIES:
        print("表面空孔生成: 有効")
        print(f"  モード: {VACANCY_MODE}")
        if VACANCY_MODE == 'enumeration':
            print(f"  網羅的生成: 空孔0..{VACANCY_COUNT}個の範囲で生成")
        else:
            print(f"  割合: {VACANCY_FRACTION}")
            print(f"  個数: {VACANCY_COUNT}")
            if VACANCY_MODE == 'labels':
                print(f"  ラベル: {VACANCY_LABELS}")
    print(f"出力ファイル: {output_cif}")
    
    try:
        # CIFファイルを読み込み
        print("CIFファイルを読み込み中...")
        cif_data = read_cif_file(input_cif)
        print(f"元の構造: {len(cif_data['atoms'])}個の原子")
        print(f"元のセルサイズ: a={cif_data['cell_a']:.3f}, b={cif_data['cell_b']:.3f}, c={cif_data['cell_c']:.3f} Å")
        # 吸着原子の自動設定（デフォルト）
        if str(globals().get('ADSORBATE_ELEMENT', 'auto')).lower() in ['auto', '']:
            try:
                type_counts = {}
                for atom in cif_data['atoms']:
                    t = atom.get('type', '').strip() or 'X'
                    type_counts[t] = type_counts.get(t, 0) + 1
                # 最頻出元素を採用
                inferred = max(type_counts.items(), key=lambda kv: kv[1])[0] if type_counts else 'X'
                globals()['ADSORBATE_ELEMENT'] = inferred
                print(f"吸着原子: {inferred}（入力CIFから自動設定）")
            except Exception as e:
                print(f"吸着原子の自動設定に失敗: {e}")
        
        # スーパーセルを作成
        print("スーパーセルを作成中...")
        supercell_data = create_supercell(cif_data, nx, ny, nz)
        print(f"スーパーセル: {len(supercell_data['atoms'])}個の原子")
        print(f"スーパーセルサイズ: a={supercell_data['cell_a']:.3f}, b={supercell_data['cell_b']:.3f}, c={supercell_data['cell_c']:.3f} Å")
        
        # 初期構造を設定（真空層は後で調整）
        final_data = supercell_data
        
        # 表面原子を識別
        if IDENTIFY_SURFACE:
            print("表面原子を識別中...")
            surface_data = identify_surface_atoms(final_data, SURFACE_THRESHOLD)
            print(f"表面原子: {len(surface_data['surface_atoms'])}個")
            print(f"バルク原子: {len(surface_data['bulk_atoms'])}個")
            print(f"表面Z座標範囲: {surface_data['surface_z_range'][0]:.3f} - {surface_data['surface_z_range'][1]:.3f}")
            # 空孔候補（表面原子）の座標を出力
            print_surface_vacancy_candidates(surface_data)
            final_data = surface_data
        
        # 原子層を識別
        if IDENTIFY_LAYERS:
            print("原子層を識別中...")
            layer_data = identify_atomic_layers(final_data, LAYER_TOLERANCE)
            print(f"パターンベース層数: {layer_data['total_layers']}")
            print("各層の情報:")
            for layer_num, layer_info in layer_data['layer_info'].items():
                print(f"  層 {layer_num}: Z座標 {layer_info['z_coordinate']:.6f}, 原子数 {layer_info['atom_count']}個")
            print(f"ユニークなZ座標数: {len(layer_data['unique_z_values'])}")

            # 上端の層を、底面(層1)のXYパターンに一致するまで削除
            print("上端を底面の層パターンに合わせるための削除処理を実行中...")
            trimmed = trim_top_layers_to_match_bottom(layer_data, LAYER_TOLERANCE, verbose=True)
            if trimmed.get('layers_removed', 0) > 0:
                print(f"上端層の削除完了: {trimmed['layers_removed']} 層削除")
            else:
                print("上端層の削除は不要でした（既に一致）")

            # 削除後、表面・層を再識別（この段階では真空層はまだ調整しない）
            re_surface = identify_surface_atoms(trimmed, SURFACE_THRESHOLD) if IDENTIFY_SURFACE else trimmed
            re_layers = identify_atomic_layers(re_surface, LAYER_TOLERANCE) if IDENTIFY_LAYERS else re_surface
            final_data = re_layers

        # 層識別を行わない場合も、この段階では真空層はまだ調整しない
        
        # 表面空孔を生成（必要なら）→ 生成後に表面識別と層識別を再実行
        if CREATE_SURFACE_VACANCIES and VACANCY_MODE != "enumeration":
            print("表面空孔を生成中...")
            vac_data = create_surface_vacancies(
                final_data,
                mode=VACANCY_MODE,
                count=VACANCY_COUNT,
                labels=VACANCY_LABELS
            )
            print(f"空孔生成後の原子数: {len(vac_data['atoms'])}個")

            # 表面再識別
            if IDENTIFY_SURFACE:
                print("空孔生成後の表面原子を再識別中...")
                vac_surface = identify_surface_atoms(vac_data, SURFACE_THRESHOLD)
                print(f"表面原子: {len(vac_surface['surface_atoms'])}個")
                print(f"バルク原子: {len(vac_surface['bulk_atoms'])}個")
                print(f"表面Z座標範囲: {vac_surface['surface_z_range'][0]:.3f} - {vac_surface['surface_z_range'][1]:.3f}")
                vac_data = vac_surface

            # 層の再識別
            if IDENTIFY_LAYERS:
                print("空孔生成後の原子層を再識別中...")
                vac_layer = identify_atomic_layers(vac_data, LAYER_TOLERANCE)
                print(f"パターンベース層数: {vac_layer['total_layers']}")
                print("各層の情報:")
                for layer_num, layer_info in vac_layer['layer_info'].items():
                    print(f"  層 {layer_num}: Z座標 {layer_info['z_coordinate']:.6f}, 原子数 {layer_info['atom_count']}個")
                print(f"ユニークなZ座標数: {len(vac_layer['unique_z_values'])}")
                vac_data = vac_layer

            final_data = vac_data
        elif CREATE_SURFACE_VACANCIES and VACANCY_MODE == "enumeration":
            print("enumerationモード: 空孔は網羅的生成で後から作成されます")
        
        # 最近接原子間距離を計算（最終構造に対して）
        if GENERATE_ADSORPTION_SITES:
            print("最近接原子間距離を計算中（最終構造に対して）...")
            # 冗長出力を避けるため verbose=False
            nn_distance = calculate_nearest_neighbor_distance(final_data, verbose=False)
        
        # 吸着サイトを生成
        if GENERATE_ADSORPTION_SITES and IDENTIFY_LAYERS:
            print("吸着サイトを生成中...")
            adsorption_data = generate_adsorption_sites(final_data, final_data, nn_distance)
            print(f"最近接原子間距離: {adsorption_data['nn_distance']:.3f} Å")
            print(f"表面層: 層 {adsorption_data['surface_layer']}")
            print("吸着サイト数:")
            for site_type, sites in adsorption_data['adsorption_sites'].items():
                print(f"  {site_type}: {len(sites)}個")
            final_data = adsorption_data

            # --- 網羅的生成が有効ならここで一括生成・保存 ---
            if ENUMERATE_SURFACE_STATES:
                print("網羅的生成モード: 空孔/吸着の組合せを出力します")
                # 必要ならサマリーTXTを先に出力（選定adatomは無し）
                if OUTPUT_SITE_SUMMARY_TXT:
                    # TXTは新しい階層構造のsummaryディレクトリに保存
                    base_path = Path(output_cif)
                    candidates_root = Path(OUTPUT_DIR) / base_path.stem
                    summary_dir = candidates_root / "summary"
                    os.makedirs(summary_dir, exist_ok=True)
                    txt_filename = str(summary_dir / (base_path.stem + '_adsorption_sites.txt'))
                    summary_data = dict(adsorption_data)
                    summary_data['atoms'] = final_data['atoms']
                    summary_data['vacancy_positions'] = final_data.get('vacancy_positions', adsorption_data.get('vacancy_positions', []))
                    write_adsorption_sites_txt(txt_filename, summary_data)
                enumerate_surface_states(
                    base_struct_after_trim=final_data,
                    output_cif=output_cif,
                    ads_element=ADSORBATE_ELEMENT,
                    max_vac_count=VACANCY_COUNT,
                    max_adatom_count=ADATOM_COUNT,
                    min_distance_factor=ADATOM_MIN_DISTANCE_FACTOR,
                    enum_max_vac=ENUM_MAX_VACANCY_COMB_PER_K,
                    enum_max_ads=ENUM_MAX_ADATOM_COMB_PER_K,
                    dedup_digits=ENUM_DEDUP_DIGITS,
                    mirror_both=MIRROR_SURFACE_STATE_BOTH_SIDES,
                    verbose=True,
                    create_structures=ENUM_CREATE_STRUCTURES,
                    show_stats=ENUM_SHOW_STATISTICS,
                )
                # 移植時の変更点: 生成したCIF一覧の列挙台帳CSVを出力
                # (docs/design/13_stage1_enumerate_stage2_dedup.md Stage1 e.)
                write_enumeration_ledger_csv(output_cif, args.facet, args.mode)
                # 通常の単一構造出力はスキップ（または続行可）
                print("網羅的生成を完了しました。")
                return

            # --- adatom サイトを選定（ADATOM_COUNT > 0 のとき, 決定論的） ---
            selected_adatom_sites = []
            if ADATOM_COUNT > 0:
                print(f"adatom選定: 目標 {ADATOM_COUNT} 個, 最小距離係数 {ADATOM_MIN_DISTANCE_FACTOR} (決定論的)")
                selected_adatom_sites = select_adatom_sites_deterministic(
                    adsorption_data,
                    desired_count=ADATOM_COUNT,
                    min_factor=ADATOM_MIN_DISTANCE_FACTOR,
                )
                print(f"adatom選定: 実選定 {len(selected_adatom_sites)} 個")

            # --- 両端を同一表面状態に揃える（空孔・adatom） ---
            if MIRROR_SURFACE_STATE_BOTH_SIDES:
                # 1) 上端表面に空孔パターンを適用
                mirrored_vac = apply_vacancy_pattern_to_top_surface(final_data, tol=LAYER_TOLERANCE, verbose=True)
                # 表面・層の再識別
                mirrored_surface = identify_surface_atoms(mirrored_vac, SURFACE_THRESHOLD) if IDENTIFY_SURFACE else mirrored_vac
                mirrored_layers = identify_atomic_layers(mirrored_surface, LAYER_TOLERANCE) if IDENTIFY_LAYERS else mirrored_surface
                final_data = mirrored_layers
            
            # 吸着サイトの座標情報をtxtファイルとして保存
            if OUTPUT_SITE_SUMMARY_TXT:
                # TXTは新しい階層構造のsummaryディレクトリに保存
                base_path = Path(output_cif)
                candidates_root = Path(OUTPUT_DIR) / f"{base_path.stem}_candidates"
                summary_dir = candidates_root / "summary"
                os.makedirs(summary_dir, exist_ok=True)
                txt_filename = str(summary_dir / (base_path.stem + '_adsorption_sites.txt'))
                # ミラー分のadatomを算出（必要なら）
                mirrored_selected_sites = []
                if MIRROR_SURFACE_STATE_BOTH_SIDES and selected_adatom_sites:
                    mirrored_selected_sites = mirror_selected_adatom_sites(selected_adatom_sites, final_data)
                # 最新の原子配列/空孔を反映したサマリー用データ
                # サマリーは最終の真空層適用後の座標で出力
                if VACUUM_LAYER:
                    final_centered, summary_centered = recenter_structure_and_adsorption(final_data, adsorption_data, VACUUM_THICKNESS)
                else:
                    final_centered, summary_centered = final_data, adsorption_data
                summary_data = dict(summary_centered)
                summary_data['atoms'] = final_centered['atoms']
                summary_data['vacancy_positions'] = final_centered.get('vacancy_positions', adsorption_data.get('vacancy_positions', []))
                write_adsorption_sites_txt(
                    txt_filename,
                    summary_data,
                    selected_sites=selected_adatom_sites if selected_adatom_sites else None,
                    mirrored_selected_sites=mirrored_selected_sites if mirrored_selected_sites else None,
                )
                print(f"吸着サイト座標情報を保存しました: {txt_filename}")
            
            # 吸着サイトにユーザー指定原子を配置したCIFファイルを生成
            ads_el = ADSORBATE_ELEMENT
            ads_cif_filename = generate_adsorbate_filename(output_cif, ads_el)
            if selected_adatom_sites:
                # adsorption_data を薄いコピーして、選定したサイトだけ残す
                filtered = {
                    'cell_a': adsorption_data['cell_a'],
                    'cell_b': adsorption_data['cell_b'],
                    'cell_c': adsorption_data['cell_c'],
                    'cell_alpha': adsorption_data['cell_alpha'],
                    'cell_beta': adsorption_data['cell_beta'],
                    'cell_gamma': adsorption_data['cell_gamma'],
                    'atoms': adsorption_data['atoms'],
                    'layer_info': adsorption_data['layer_info'],
                    'nn_distance': adsorption_data['nn_distance'],
                    'surface_layer': adsorption_data['surface_layer'],
                    'adsorption_sites': {'top': [], 'hollow': [], 'bridge': []},
                }
                for stype, site in selected_adatom_sites:
                    filtered['adsorption_sites'][stype].append(site)
                # 上端ミラー分も追加
                if MIRROR_SURFACE_STATE_BOTH_SIDES:
                    mirrored_sites = mirror_selected_adatom_sites(selected_adatom_sites, final_data)
                    for stype, site in mirrored_sites:
                        filtered['adsorption_sites'][stype].append(site)
                # 最終直前に真空層適用
                if VACUUM_LAYER:
                    final_centered, filtered_centered = recenter_structure_and_adsorption(final_data, filtered, VACUUM_THICKNESS)
                else:
                    final_centered, filtered_centered = final_data, filtered
                write_cif_with_adsorbate(ads_cif_filename, final_centered, filtered_centered, ads_el)
            else:
                if VACUUM_LAYER:
                    final_centered, ads_centered = recenter_structure_and_adsorption(final_data, adsorption_data, VACUUM_THICKNESS)
                else:
                    final_centered, ads_centered = final_data, adsorption_data
                write_cif_with_adsorbate(ads_cif_filename, final_centered, ads_centered, ads_el)
            print(f"吸着原子({ads_el})配置CIFファイルを保存しました: {ads_cif_filename}")
            
            # 非列挙モードでも最終構造の注釈TXTを出力
            try:
                # 注釈TXTは新しい階層構造のsummaryディレクトリに保存
                base_path = Path(ads_cif_filename)
                candidates_root = Path(OUTPUT_DIR) / base_path.stem
                summary_dir = candidates_root / "summary"
                os.makedirs(summary_dir, exist_ok=True)
                annot_path = summary_dir / (base_path.stem + "_annotation.txt")
                write_structure_annotation_txt(
                    str(annot_path),
                    struct_like=final_data,
                    adsorption_like=(filtered if 'filtered' in locals() and selected_adatom_sites else adsorption_data),
                    layer_like=final_data,
                    element_adsorbate=ads_el,
                )
                print(f"構造注釈TXTを保存しました: {annot_path}")
            except Exception as _e:
                print(f"構造注釈TXTの保存に失敗: {_e}")
        
        # 出力ファイルを保存（本体CIFも最終の真空層適用後に保存）
        print("構造を保存中...")
        if VACUUM_LAYER:
            final_centered_only, _ = recenter_structure_and_adsorption(final_data, None, VACUUM_THICKNESS)
        else:
            final_centered_only = final_data
        write_cif_file(output_cif, final_centered_only, cif_data['content'])
        
        print(f"構造が正常に作成されました: {output_cif}")
        
    except Exception as e:
        print(f"エラーが発生しました: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
