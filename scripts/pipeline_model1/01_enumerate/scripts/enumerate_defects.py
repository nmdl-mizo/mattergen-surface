#!/usr/bin/env python3
"""
Script that converts a CIF file into a supercell and exhaustively enumerates surface-defect (vacancy/adatom) structures.

Ported from: ${PROJECT_ROOT}/surface-db/script/MakeStructure/MakeSurface_new.py
Ported to: the fragment-cell model pipeline, stage 01_enumerate
Changes made when porting:
- The hard-coded constants at the top were replaced by argparse + pipeline.yaml injection (removes a source of stale defaults)
- Added the ASYMMETRIC_ONLY logic so that --mode sym/asym can be switched in one integrated script
- ENUM_CREATE_STRUCTURES = True is forced (structure files are always written)
- Added an enumeration ledger CSV (filename, facet, mode, n_vac, n_ad, n_atoms) at the end
- Confirmed that the original has no OppositeSide (subsurface vacancy) code.
  Defects are introduced only in the outermost atomic layer, as in the existing logic.

Processing overview:
- Read the input CIF and obtain the cell constants and atomic coordinates
- Build the supercell of the specified size
- (Optional) add a vacuum layer along the C axis
- Identify surface atoms from the lowest-Z layer and print the coordinates of vacancy candidates (surface atoms)
- Identify atomic layers (XY patterns)
- Remove top layers until the top surface matches the XY pattern of the bottom layer (layer 1), so both ends have the same surface
- (Optional) create surface vacancies (random/labels/count or fraction), keep the vacancy coordinates, and re-identify surface and layers
- Compute the nearest-neighbour distance
- Generate adsorption sites (top/hollow/bridge) with periodic boundaries; top sites directly above a vacancy are excluded
- (Optional) pick a given number of adatoms at random (adatom-adatom distance >= factor x nearest-neighbour distance)
- (Optional) make both ends identical: apply the bottom vacancy pattern to the top as well, and mirror adatoms to the top with a surface-referenced dz (z_top + (z_bottom - z_site))
- Write the list of adsorption sites to a TXT file
- Write a CIF with adsorbate atoms of the specified element (or auto) placed (the element is added to the file name)
- Save the final structure (with comments) to a CIF

Usage:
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
# Settings section - injected at run time from the CLI arguments + pipeline.yaml
# =============================================================================
# The values below are placeholders at module load. The real values are overwritten into globals()
# at the start of main(), based on --config/--facet/--mode read in parse_args()
# (all parameters are injected from yaml; no CLI defaults are held).

# Path of the input CIF file
INPUT_CIF_FILE = None

# Supercell size (nx, ny, nz)
SUPERCELL_SIZE = None

# Path of the output CIF file (generated automatically if None)
OUTPUT_CIF_FILE = None

# Output directory
OUTPUT_DIR = None

# Flag to suppress debug output (detailed log)
DEBUG_VERBOSE = False
# Whether to show duplicate statistics for every combination (if False, only the total at the end)
PRINT_DUP_STATS_PER_COMBO = False
# Whether to output a graph-based signature for every candidate structure
PRINT_GRAPH_SIGNATURES = False
# Whether to save the graph-based signature to a file
SAVE_GRAPH_SIGNATURES_TO_FILE = False

def debug_print(*args, **kwargs):
    if DEBUG_VERBOSE:
        print(*args, **kwargs)

# Vacuum layer settings
VACUUM_LAYER = True  # whether to insert a vacuum layer
VACUUM_THICKNESS = 10.0  # thickness of the vacuum layer (A) - added at both ends

# Surface atom identification settings
IDENTIFY_SURFACE = True  # whether to identify surface atoms
SURFACE_THRESHOLD = 0.1  # threshold for surface atom identification (fractional) - currently unused
# Which surface is targeted: 'bottom' or 'top'
SURFACE_SIDE = "top"

# Atomic layer identification settings
IDENTIFY_LAYERS = True  # whether to identify atomic layers
LAYER_TOLERANCE = 1e-6  # tolerance for atomic layer identification

# Adsorption site generation settings
GENERATE_ADSORPTION_SITES = True  # whether to generate adsorption sites
ADSORBATE_ELEMENT = "Pt"  # element symbol of the adsorbate; if "auto", the atom species of the input CIF is used
ADATOM_COUNT = 2  # number of adatoms to add (none if 0)
ADATOM_MIN_DISTANCE_FACTOR = None  # minimum adatom-adatom distance threshold = factor * nearest-neighbour distance (nn_distance)
MIRROR_SURFACE_STATE_BOTH_SIDES = False  # whether to reflect vacancies/adatoms at both ends (make both ends identical)

# Constraints on candidate structures
# If True, candidates are limited to "adatom count == vacancy count" (applied to both enumeration and statistics; corresponds to mode=sym)
ENFORCE_EQUAL_ADATOM_AND_VACANCY = True
# If True, candidates are limited to "adatom count != vacancy count" (corresponds to mode=asym; exclusive with ENFORCE_EQUAL...)
ASYMMETRIC_ONLY = False

# Exhaustive generation settings (almost without duplicates)
ENUMERATE_SURFACE_STATES = True  # if True, exhaustively generate vacancies 0..VACANCY_COUNT and adatoms 0..ADATOM_COUNT
ENUM_MAX_VACANCY_COMB_PER_K = 100000  # maximum number of combinations per vacancy count k (upper limit) - raised for exhaustive generation
ENUM_MAX_ADATOM_COMB_PER_K = 500000  # maximum number of combinations per adatom count k (upper limit) - raised for exhaustive generation
ENUM_DEDUP_DIGITS = 3  # rounding digits for duplicate detection (fractional coordinates)
ENUM_CREATE_STRUCTURES = True # always True (structure files are always written; changed when porting)
ENUM_SHOW_STATISTICS = True  # True: print the number of candidate structures and the total

# Summary TXT output settings
OUTPUT_SITE_SUMMARY_TXT = True  # whether to write a summary TXT of adsorption sites / surface atoms etc.
OUTPUT_DUPLICATION_STATS_TXT = True  # whether to write the duplicate removal statistics to a TXT file

# Whether CLI arguments take precedence (launching via the old sys.argv is not used in this ported version)
USE_COMMAND_LINE_ARGS = False

# Surface vacancy generation settings
CREATE_SURFACE_VACANCIES = True  # turn some surface atoms into vacancies
VACANCY_MODE = "enumeration"  # "labels" or "enumeration" (exhaustive generation)
VACANCY_COUNT = 2  # maximum number of vacancies for exhaustive generation (generated over 0..VACANCY_COUNT)
VACANCY_LABELS = []  # when specifying explicitly by label (e.g. ["Pt1", "Pt5"])

# =============================================================================
# End of settings section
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
    (porting policy a: turn global constants into CLI arguments)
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

    # change made when porting: always force output of structure files
    g["ENUM_CREATE_STRUCTURES"] = True

    return config


def read_cif_file(filename):
    """Read a CIF file and extract the structure information"""
    with open(filename, 'r') as f:
        content = f.read()
    
    # extract the cell parameters
    cell_a = float(re.search(r'_cell_length_a\s+([\d.]+)', content).group(1))
    cell_b = float(re.search(r'_cell_length_b\s+([\d.]+)', content).group(1))
    cell_c = float(re.search(r'_cell_length_c\s+([\d.]+)', content).group(1))
    cell_alpha = float(re.search(r'_cell_angle_alpha\s+([\d.]+)', content).group(1))
    cell_beta = float(re.search(r'_cell_angle_beta\s+([\d.]+)', content).group(1))
    cell_gamma = float(re.search(r'_cell_angle_gamma\s+([\d.]+)', content).group(1))
    
    # extract the atomic coordinates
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
            elif not parts:  # an empty line ends the atom section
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
    """Create a supercell"""
    # new cell parameters
    new_cell_a = cif_data['cell_a'] * nx
    new_cell_b = cif_data['cell_b'] * ny
    new_cell_c = cif_data['cell_c'] * nz
    
    # generate the new atomic coordinates
    new_atoms = []
    atom_id = 1
    
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                for atom in cif_data['atoms']:
                    new_x = (atom['x'] + i) / nx
                    new_y = (atom['y'] + j) / ny
                    new_z = (atom['z'] + k) / nz
                    
                    # normalize coordinates to the range 0-1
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
    """Add vacuum layers at both ends along the C axis"""
    # new cell parameters (add the vacuum layers along the C axis)
    new_cell_c = cif_data['cell_c'] + 2 * vacuum_thickness
    
    # adjust the atomic coordinates (shift to the centre by the vacuum thickness)
    new_atoms = []
    for atom in cif_data['atoms']:
        # adjust the Z coordinate by the vacuum thickness (expand around 0.5)
        # normalize the original coordinates to 0-1 and add the offset for the vacuum thickness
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
    """After removing atomic layers, re-centre the atoms and secure equal vacuum layers at both ends
    
    Args:
        cif_data: structure data after layer removal
        vacuum_thickness: thickness of the vacuum layer added at each end (A)
        layer_tolerance: tolerance for layer identification
    
    Returns:
        structure data with the atoms re-centred
    """
    atoms = cif_data['atoms']
    if not atoms:
        return cif_data
    
    # get the current Z range of the atoms (fractional)
    min_z = min(a['z'] for a in atoms)
    max_z = max(a['z'] for a in atoms)
    current_thickness_frac = max_z - min_z
    
    # compute the thickness in real distance
    current_cell_c = cif_data['cell_c']
    current_thickness_real = current_thickness_frac * current_cell_c
    
    # new cell parameters (add vacuum layers at both ends)
    new_cell_c = current_thickness_real + 2 * vacuum_thickness
    
    # re-centre the atoms (computed in real distance)
    new_atoms = []
    for atom in atoms:
        # convert the current Z coordinate to real distance
        current_z_real = atom['z'] * current_cell_c
        
        # normalization in real distance (range 0-1)
        normalized_z_real = (current_z_real - (min_z * current_cell_c)) / current_thickness_real
        
        # position in real distance in the new cell
        new_z_real = normalized_z_real * current_thickness_real + vacuum_thickness
        
        # convert to fractional coordinates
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
    
    # keep the existing keys (layer_info, surface_atoms, bulk_atoms, etc.)
    for key in ['layer_info', 'surface_atoms', 'bulk_atoms', 'total_layers', 'unique_z_values', 'pattern_groups', 'surface_z_range']:
        if key in cif_data:
            result[key] = cif_data[key]
    
    # if layer_info exists, update the Z coordinates
    if 'layer_info' in result:
        for layer_num, layer_info in result['layer_info'].items():
            # adjust the layer Z coordinate to the new cell parameters (real-distance basis)
            old_z = layer_info['z_coordinate']
            old_z_real = old_z * current_cell_c
            normalized_z_real = (old_z_real - (min_z * current_cell_c)) / current_thickness_real
            new_z_real = normalized_z_real * current_thickness_real + vacuum_thickness
            layer_info['z_coordinate'] = new_z_real / new_cell_c
    
    # also update surface_z_range
    if 'surface_z_range' in result:
        old_min_z, old_max_z = result['surface_z_range']
        old_min_z_real = old_min_z * current_cell_c
        old_max_z_real = old_max_z * current_cell_c
        normalized_min_z_real = (old_min_z_real - (min_z * current_cell_c)) / current_thickness_real
        normalized_max_z_real = (old_max_z_real - (min_z * current_cell_c)) / current_thickness_real
        new_min_z_real = normalized_min_z_real * current_thickness_real + vacuum_thickness
        new_max_z_real = normalized_max_z_real * current_thickness_real + vacuum_thickness
        result['surface_z_range'] = (new_min_z_real / new_cell_c, new_max_z_real / new_cell_c)
    
    # also update unique_z_values
    if 'unique_z_values' in result:
        new_unique_z_values = []
        for old_z in result['unique_z_values']:
            old_z_real = old_z * current_cell_c
            normalized_z_real = (old_z_real - (min_z * current_cell_c)) / current_thickness_real
            new_z_real = normalized_z_real * current_thickness_real + vacuum_thickness
            new_unique_z_values.append(new_z_real / new_cell_c)
        result['unique_z_values'] = sorted(new_unique_z_values)
    
    # also update the Z coordinates of vacancy_positions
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
    """Centre the substrate atoms and adsorption sites (adatoms) on the same real-distance scale,
    and give vacuum layers of the specified thickness (one-sided thickness) at both ends.

    - input: struct_like is a dict containing 'atoms' and the cell information
            adsorption_like is a dict containing 'adsorption_sites'
    - output: a tuple (new_struct, new_adsorption)
    """
    if not struct_like or not struct_like.get('atoms'):
        return struct_like, adsorption_like

    atoms = struct_like['atoms']
    min_z_atoms = min(a['z'] for a in atoms)
    max_z_atoms = max(a['z'] for a in atoms)

    # adatoms (adsorption sites) are also included in the outermost-layer decision
    min_z_sites = None
    max_z_sites = None
    if adsorption_like and isinstance(adsorption_like.get('adsorption_sites'), dict):
        for t in ['top', 'hollow', 'bridge']:
            for s in (adsorption_like['adsorption_sites'].get(t, []) or []):
                z = float(s.get('z', 0.0))
                min_z_sites = z if min_z_sites is None else min(min_z_sites, z)
                max_z_sites = z if max_z_sites is None else max(max_z_sites, z)

    # the outermost layer is whichever of substrate/adatom is further out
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

    # re-position the substrate atoms
    new_atoms = []
    for a in atoms:
        na = a.copy()
        na['z'] = frac_to_new_frac(a['z'])
        new_atoms.append(na)

    new_struct = dict(struct_like)
    new_struct['atoms'] = new_atoms
    new_struct['cell_c'] = new_cell_c

    # update the accompanying information (layer z, surface_z_range, unique_z_values, vacancy_positions)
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

    # re-position the adsorption sites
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
    """Identify surface atoms (the bottom or top end depending on SURFACE_SIDE)"""
    # sort by Z coordinate
    sorted_atoms = sorted(cif_data['atoms'], key=lambda x: x['z'])
    
    # get the Z coordinate of the target side
    if SURFACE_SIDE == 'top':
        target_z = sorted_atoms[-1]['z'] if sorted_atoms else 0.0
    else:
        target_z = sorted_atoms[0]['z'] if sorted_atoms else 0.0
    
    # identify the atoms at the target Z coordinate
    surface_z_values = set()
    for atom in sorted_atoms:
        if abs(atom['z'] - target_z) < 1e-6:  # allow for floating-point error
            surface_z_values.add(atom['z'])
    
    # identify only the atoms at the target Z coordinate as surface atoms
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
    
    # merge the results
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
    """Helper that identifies surface atoms according to the given side ('top'|'bottom')."""
    original = globals().get('SURFACE_SIDE', 'bottom')
    try:
        globals()['SURFACE_SIDE'] = 'top' if str(side).lower() == 'top' else 'bottom'
        return identify_surface_atoms(cif_data, surface_threshold)
    finally:
        globals()['SURFACE_SIDE'] = original

def print_surface_vacancy_candidates(cif_surface_data):
    """Print the list of surface atoms (fractional coordinates) that are vacancy candidates to stdout"""
    try:
        surface_atoms = cif_surface_data.get('surface_atoms', [])
        if not surface_atoms:
            print("Vacancy candidates: no surface atoms found")
            return
        print("Vacancy candidates (surface atoms) coordinate list: fractional x y z")
        print("# idx  label    x          y          z")
        for idx, atom in enumerate(surface_atoms, 1):
            print(f"{idx:3d}  {atom['label']:<6}  {atom['x']:>10.6f}  {atom['y']:>10.6f}  {atom['z']:>10.6f}")
    except Exception as e:
        print(f"Error while printing the vacancy candidate list: {e}")

def identify_atomic_layers(cif_data, layer_tolerance=1e-6):
    """Identify atomic layers along the C axis (for the Pt(111) face, 3 layers make one period)"""
    # sort by Z coordinate
    sorted_atoms = sorted(cif_data['atoms'], key=lambda x: x['z'])
    
    # get the unique Z coordinates
    unique_z_values = []
    for atom in sorted_atoms:
        z = atom['z']
        # compare with the existing Z coordinates to decide whether this is a new layer
        is_new_layer = True
        for existing_z in unique_z_values:
            if abs(z - existing_z) < layer_tolerance:
                is_new_layer = False
                break
        if is_new_layer:
            unique_z_values.append(z)
    
    # sort by Z coordinate
    unique_z_values.sort()
    
    # detect the 3-layer period (for the Pt(111) face)
    # analyse the X,Y coordinate pattern of each layer
    layer_patterns = {}
    for z_value in unique_z_values:
        layer_atoms = [atom for atom in cif_data['atoms'] if abs(atom['z'] - z_value) < layer_tolerance]
        # get the X,Y coordinate pattern
        xy_pattern = []
        for atom in layer_atoms:
            xy_pattern.append((round(atom['x'], 6), round(atom['y'], 6)))
        xy_pattern.sort()
        layer_patterns[z_value] = xy_pattern
    
    # group layers that have the same X,Y pattern
    pattern_groups = {}
    pattern_counter = 1
    
    for z_value in unique_z_values:
        xy_pattern = layer_patterns[z_value]
        pattern_key = tuple(xy_pattern)
        
        if pattern_key not in pattern_groups:
            pattern_groups[pattern_key] = pattern_counter
            pattern_counter += 1
    
    # assign a layer number to each atom
    layered_atoms = []
    layer_info = {}
    
    # track the minimum Z coordinate of each layer number
    layer_min_z = {}
    
    # first, assign layer numbers to all atoms
    for z_value in unique_z_values:
        xy_pattern = layer_patterns[z_value]
        pattern_key = tuple(xy_pattern)
        layer_number = pattern_groups[pattern_key]
        
        # update the minimum Z coordinate of each layer number
        if layer_number not in layer_min_z or z_value < layer_min_z[layer_number]:
            layer_min_z[layer_number] = z_value
        
        for atom in cif_data['atoms']:
            if abs(atom['z'] - z_value) < layer_tolerance:
                atom_copy = atom.copy()
                atom_copy['layer_number'] = layer_number  # pattern-based layer number
                atom_copy['layer_z'] = z_value
                layered_atoms.append(atom_copy)
    
    # build the information of each layer number
    for layer_number in pattern_groups.values():
        layer_atoms = [atom for atom in layered_atoms if atom['layer_number'] == layer_number]
        layer_info[layer_number] = {
            'z_coordinate': layer_min_z[layer_number],  # use the minimum Z coordinate
            'atom_count': len(layer_atoms),
            'atoms': layer_atoms,
            'xy_pattern': layer_patterns[layer_min_z[layer_number]]  # use the pattern at the minimum Z coordinate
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
    """Trim for consistency of the layer patterns.

    - if SURFACE_SIDE != 'top' (default): remove top layers to match the bottom pattern
    - if SURFACE_SIDE == 'top': remove bottom layers to match the top pattern

    Returns the structure dict with 'atoms' updated. 'layers_removed' holds the number of removed layers.
    """
    atoms = list(cif_layer_data['atoms'])
    if not atoms or 'layer_info' not in cif_layer_data or not cif_layer_data['layer_info']:
        return cif_layer_data

    tol = layer_tolerance
    # decide the target layer pattern
    side = globals().get('SURFACE_SIDE', 'bottom')
    if str(side).lower() == 'top':
        # target the top pattern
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
        # target the bottom pattern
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
            # remove layers on the bottom side to match the top pattern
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
                print(f"Bottom layer removed: z~{bottom_z:.6f}, {removed} atoms")
            if removed == 0:
                break
        else:
            # remove layers on the top side to match the bottom pattern (conventional behaviour)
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
                print(f"Top layer removed: z~{top_z:.6f}, {removed} atoms")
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
    """Apply the vacancy pattern (vacancy_positions) created on the bottom surface to the top surface as well.

    - among the atoms near the top surface (top_z), remove those whose XY matches vacancy_positions
    - returns a new dict with 'atoms' updated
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
        print(f"Vacancies reflected on the top surface: removed {len(removed)} atoms (vacancy pattern applied)")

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
    """Mirror the selected adatom sites to the top side (inverted about the surface).

    Let z_bottom be the bottom surface Z and z_top the top surface Z.
    The outward offset from the surface of the bottom-side adatom, dz = (z_bottom - z_site),
    is reflected on the top side as z' = z_top + dz.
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
        offset = (z_bottom - site['z'])  # outward offset from the bottom surface (fractional)
        mirrored_site['z'] = (z_top + offset) % 1.0
        mirrored_site['x'] = site['x'] % 1.0
        mirrored_site['y'] = site['y'] % 1.0
        mirrored.append((site_type, mirrored_site))
    return mirrored

def create_surface_vacancies(cif_data,
                             mode="labels",
                             count=0,
                             labels=None):
    """Turn some of the surface atoms into vacancies

    Args:
        cif_data: dict after identify_surface_atoms() (preferably 'atoms' contains 'is_surface')
        mode: 'random', 'labels' or 'enumeration'
        fraction: fraction of the number of surface atoms (0.0-1.0) - not used in enumeration mode
        count: number of atoms removed from the surface (if 0, the fraction or labels are used)
        labels: list of atom labels to remove (when mode='labels')
        seed: seed for random selection - not used in enumeration mode

    Returns:
        new structure dict after atom removal (derived keys such as 'surface_atoms' are not included, to be recomputed)
    """
    if labels is None:
        labels = []

    # extract the surface atom candidates (selected according to SURFACE_SIDE)
    atoms = cif_data['atoms']
    if len(atoms) == 0:
        print("Warning: no atoms exist, so vacancy generation is skipped")
        return cif_data
    if SURFACE_SIDE == 'top':
        target_z_value = max(a['z'] for a in atoms)
    else:
        target_z_value = min(a['z'] for a in atoms)
    surface_candidates = [a for a in atoms if abs(a['z'] - target_z_value) < 1e-6]

    if len(surface_candidates) == 0:
        print("Warning: no surface atoms detected, so vacancy generation is skipped")
        return cif_data

    # decide the atoms to remove
    removal_labels = set()
    if mode == 'labels' and labels:
        label_set = set(labels)
        for atom in surface_candidates:
            if atom['label'] in label_set:
                removal_labels.add(atom['label'])
        if not removal_labels:
            print("Warning: the specified labels do not exist on the surface, so vacancy generation is skipped")
            return cif_data
    elif mode == 'enumeration':
        # enumeration mode: vacancies are not created here; they are created later by exhaustive generation
        print("Info: in enumeration mode, vacancies are created later by exhaustive generation")
        return cif_data
    else:
        # no random generation -> deterministically select count atoms from the beginning
        population = [atom['label'] for atom in sorted(surface_candidates, key=lambda a: a['label'])]
        count = max(0, min(int(count), len(population)))
        if count <= 0:
            print("Info: the number of vacancies to remove is 0, so processing is skipped")
            return cif_data
        removal_labels.update(population[:count])

    # perform the atom removal
    before_count = len(atoms)
    # information on the removed atoms (kept as vacancy coordinates)
    removed_atoms_info = [
        {'label': a['label'], 'x': a['x'], 'y': a['y'], 'z': a['z']}
        for a in atoms if a['label'] in removal_labels
    ]
    new_atoms = [a for a in atoms if a['label'] not in removal_labels]
    removed_count = before_count - len(new_atoms)

    print(f"Surface vacancies: planned removals {len(removal_labels)} atoms, actual removals {removed_count} atoms")
    if removed_count > 0:
        # show the removed labels (at most 20)
        preview = list(removal_labels)[:20]
        print(f"Removed labels (partial): {preview}{' ...' if len(removal_labels) > 20 else ''}")

    # invalidate the derived keys to prompt recomputation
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
    """Merge duplicate adsorption sites"""
    import math
    
    # collect all sites into one list
    all_sites = []
    for site_type, sites in adsorption_sites.items():
        for site in sites:
            site_copy = site.copy()
            site_copy['original_type'] = site_type
            all_sites.append(site_copy)
    
    # detect and merge duplicates
    merged_sites = []
    tolerance = 0.01  # tolerance in fractional coordinates
    
    for site in all_sites:
        is_duplicate = False
        
        for existing_site in merged_sites:
            # compute the coordinate distance
            dx = abs(site['x'] - existing_site['x'])
            dy = abs(site['y'] - existing_site['y'])
            dz = abs(site['z'] - existing_site['z'])
            
            # take the periodic boundary conditions into account
            dx = min(dx, abs(dx - 1))
            dy = min(dy, abs(dy - 1))
            
            # duplicate decision
            if dx < tolerance and dy < tolerance and dz < tolerance:
                is_duplicate = True
                # add the type to the existing site
                if 'merged_types' not in existing_site:
                    existing_site['merged_types'] = [existing_site['original_type']]
                existing_site['merged_types'].append(site['original_type'])
                break
        
        if not is_duplicate:
            merged_sites.append(site)
    
    # convert the merged sites back to the original format
    merged_adsorption_sites = {
        'top': [],
        'hollow': [],
        'bridge': []
    }
    
    for site in merged_sites:
        # priority: top > hollow > bridge
        if 'top' in site.get('merged_types', [site['original_type']]):
            final_type = 'top'
        elif 'hollow' in site.get('merged_types', [site['original_type']]):
            final_type = 'hollow'
        else:
            final_type = 'bridge'
        
        # keep the original type information
        site_copy = site.copy()
        site_copy['type'] = final_type
        if 'merged_types' in site_copy:
            # make the duplicate types unique and sort
            unique_types = sorted(list(set(site_copy['merged_types'])))
            site_copy['merged_types'] = unique_types
        
        merged_adsorption_sites[final_type].append(site_copy)
    
    return merged_adsorption_sites

def calculate_cell_vectors(cell_params):
    """Compute the lattice vectors from the cell parameters"""
    a = cell_params['cell_a']
    b = cell_params['cell_b']
    c = cell_params['cell_c']
    alpha = np.radians(cell_params['cell_alpha'])
    beta = np.radians(cell_params['cell_beta'])
    gamma = np.radians(cell_params['cell_gamma'])
    
    # compute the lattice vectors
    a_vec = np.array([a, 0, 0])
    b_vec = np.array([b * np.cos(gamma), b * np.sin(gamma), 0])
    
    # computation of the c vector
    cx = c * np.cos(beta)
    cy = c * (np.cos(alpha) - np.cos(beta) * np.cos(gamma)) / np.sin(gamma)
    cz = c * np.sqrt(1 - np.cos(alpha)**2 - np.cos(beta)**2 - np.cos(gamma)**2 + 
                     2 * np.cos(alpha) * np.cos(beta) * np.cos(gamma)) / np.sin(gamma)
    c_vec = np.array([cx, cy, cz])
    
    return a_vec, b_vec, c_vec

def fractional_to_cartesian(fract_coords, cell_vectors):
    """Convert fractional coordinates to Cartesian coordinates"""
    a_vec, b_vec, c_vec = cell_vectors
    transformation_matrix = np.column_stack([a_vec, b_vec, c_vec])
    return np.dot(fract_coords, transformation_matrix.T)

def normalize_fractional_coords(x, y, z):
    """Normalize fractional coordinates to the range 0-1 (with periodic boundary conditions)"""
    x_norm = x % 1.0
    y_norm = y % 1.0
    z_norm = z % 1.0
    return x_norm, y_norm, z_norm

def calculate_periodic_distance(x1, y1, x2, y2, cell_a, cell_b, cell_gamma=90.0):
    """Compute the XY-plane distance with periodic boundary conditions (supports non-orthogonal lattices)"""
    import math
    
    # difference in fractional coordinates
    dx = x2 - x1
    dy = y2 - y1
    
    # compute the shortest distance with periodic boundary conditions (keeping the sign)
    dx_candidates = [dx, dx + 1, dx - 1]
    dy_candidates = [dy, dy + 1, dy - 1]
    
    dx = min(dx_candidates, key=abs)
    dy = min(dy_candidates, key=abs)
    
    # distance computation for a non-orthogonal lattice
    # lattice vectors: a_vec = [a, 0], b_vec = [b*cos(gamma), b*sin(gamma)]
    # squared distance = (dx*a)^2 + (dy*b)^2 + 2*dx*a*dy*b*cos(gamma)
    gamma_rad = math.radians(cell_gamma)
    cos_gamma = math.cos(gamma_rad)
    
    real_dx = dx * cell_a
    real_dy = dy * cell_b
    
    # distance formula for a non-orthogonal lattice
    distance_squared = real_dx**2 + real_dy**2 + 2 * real_dx * real_dy * cos_gamma
    
    return math.sqrt(distance_squared)

def calculate_nearest_neighbor_distance(cif_data, verbose: bool = False):
    """Compute the nearest-neighbour distance of Pt atoms in the bulk (same algorithm as Calc_NearestDistance.py)"""
    import math
    
    # get the lattice constants of the original structure
    cell_a = cif_data['cell_a']
    cell_b = cif_data['cell_b']
    cell_c = cif_data['cell_c']
    cell_alpha = cif_data['cell_alpha']
    cell_beta = cif_data['cell_beta']
    cell_gamma = cif_data['cell_gamma']
    
    if verbose:
        print(f"Lattice constants: a={cell_a:.6f}, b={cell_b:.6f}, c={cell_c:.6f} A")
        print(f"Lattice angles: alpha={cell_alpha:.6f} deg, beta={cell_beta:.6f} deg, gamma={cell_gamma:.6f} deg")
    
    # use the atomic coordinates of the original structure directly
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
        print(f"Number of atoms in the original structure: {len(original_atoms)} atoms")
    
    # compute the lattice vectors
    cell_vectors = calculate_cell_vectors(cif_data)
    a_vec, b_vec, c_vec = cell_vectors
    
    if verbose:
        print(f"Lattice vectors:")
        print(f"  a_vec: {a_vec}")
        print(f"  b_vec: {b_vec}")
        print(f"  c_vec: {c_vec}")
    
    # convert the fractional coordinates to Cartesian coordinates
    fract_coords = np.array([[atom['x'], atom['y'], atom['z']] for atom in original_atoms])
    cartesian_coords = fractional_to_cartesian(fract_coords, cell_vectors)
    
    # compute the distances of all atom pairs (with periodicity)
    min_distance = float('inf')
    min_distance_pair = None
    min_distance_indices = None
    min_distance_components = None
    
    n_atoms = len(original_atoms)
    
    for i in range(n_atoms):
        for j in range(i + 1, n_atoms):
            # search for the shortest distance taking periodicity into account
            min_pair_distance = float('inf')
            min_components = None
            
            for da in [-1, 0, 1]:
                for db in [-1, 0, 1]:
                    for dc in [-1, 0, 1]:
                        # translation by periodicity
                        translation = da * a_vec + db * b_vec + dc * c_vec
                        diff = cartesian_coords[j] - cartesian_coords[i] + translation
                        distance = np.linalg.norm(diff)
                        
                        if distance < min_pair_distance:
                            min_pair_distance = distance
                            min_components = diff
            
            # update the minimum distance
            if min_pair_distance < min_distance and min_pair_distance > 1e-6:  # exclude the same atom
                min_distance = min_pair_distance
                min_distance_pair = (original_atoms[i]['label'], original_atoms[j]['label'])
                min_distance_indices = (i, j)
                min_distance_components = min_components
    
    if verbose:
        print(f"Nearest atom pair: {min_distance_pair[0]} - {min_distance_pair[1]}")
        print(f"Indices of the nearest atoms: {min_distance_indices[0]} - {min_distance_indices[1]}")
        print(f"Coordinates of the nearest atoms (Cartesian):")
        print(f"  atom {min_distance_indices[0]} ({min_distance_pair[0]}): {cartesian_coords[min_distance_indices[0]]}")
        print(f"  atom {min_distance_indices[1]} ({min_distance_pair[1]}): {cartesian_coords[min_distance_indices[1]]}")
        print(f"Distance components (dx, dy, dz): {min_distance_components}")
        print(f"Nearest-neighbour distance: {min_distance:.6f} A")
    
    return min_distance

def generate_adsorption_sites(cif_data, layer_data, nn_distance=None):
    """Generate candidate adsorption sites on the surface"""
    import math
    
    # compute the nearest-neighbour distance if it is not given
    if nn_distance is None:
        nn_distance = calculate_nearest_neighbor_distance(cif_data)
    
    # identify the surface layer (bottom/top according to SURFACE_SIDE)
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

    # get the atoms of the surface layer (the atoms at the target Z)
    # take the periodic boundary conditions into account to include the surface atoms of neighbouring cells
    surface_atoms = []
    unique_xy_coords = set()
    
    # first, get the surface atoms in the base cell
    for atom in layer_data['atoms']:
        if abs(atom['z'] - target_z) < 1e-6:
            xy_coord = (round(atom['x'], 6), round(atom['y'], 6))
            if xy_coord not in unique_xy_coords:
                unique_xy_coords.add(xy_coord)
                surface_atoms.append(atom)
                debug_print(f"Base-cell atom added: {atom['label']} ({atom['x']:.6f}, {atom['y']:.6f}, {atom['z']:.6f})")
    
    # add the surface atoms of the neighbouring cells (with periodic boundary conditions)
    debug_print(f"Start adding neighbouring cells: {len(surface_atoms)} base-cell atoms")
    neighbor_count = 0
    
    for atom in layer_data['atoms']:
        if abs(atom['z'] - target_z) < 1e-6:
            debug_print(f"Neighbouring-cell target: {atom['label']} ({atom['x']:.6f}, {atom['y']:.6f}, {atom['z']:.6f})")
            # compute the coordinates of the neighbouring cell
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    if dx == 0 and dy == 0:  # the base cell has already been added
                        continue
                    
                    # coordinates of the neighbouring cell (before normalization)
                    neighbor_x_raw = atom['x'] + dx
                    neighbor_y_raw = atom['y'] + dy
                    
                    # add as an atom of the neighbouring cell (keep the original coordinates)
                    neighbor_atom = atom.copy()
                    neighbor_atom['x'] = neighbor_x_raw
                    neighbor_atom['y'] = neighbor_y_raw
                    neighbor_atom['label'] = f"{atom['label']}_neighbor_{dx}_{dy}"
                    surface_atoms.append(neighbor_atom)
                    neighbor_count += 1
                    debug_print(f"Neighbouring-cell atom added: {neighbor_atom['label']} ({neighbor_x_raw:.6f}, {neighbor_y_raw:.6f}, {neighbor_atom['z']:.6f})")
    
    debug_print(f"Finished adding neighbouring cells: {neighbor_count} added")
    surface_z = target_z
    
    # debug information
    debug_print(f"Minimum Z coordinate: {min_z:.6f}")
    debug_print(f"Number of surface atoms: {len(surface_atoms)} atoms")
    debug_print(f"Nearest-neighbour distance: {nn_distance:.3f} A")
    debug_print(f"Cell C-axis length: {cif_data['cell_c']:.3f} A")
    debug_print("Coordinates of the surface atoms:")
    for i, atom in enumerate(surface_atoms[:10]):  # show the first 10
        debug_print(f"  {i+1}: {atom['label']} ({atom['x']:.6f}, {atom['y']:.6f}, {atom['z']:.6f})")
    if len(surface_atoms) > 10:
        debug_print(f"  ... {len(surface_atoms) - 10} more")
    debug_print("Layer information:")
    for layer_num, layer_info in layer_data['layer_info'].items():
        debug_print(f"  Layer {layer_num}: Z coordinate {layer_info['z_coordinate']:.6f}")
    
    # identify the surface layer number (redefine the layer with the smallest Z coordinate as 1)
    surface_layer = 1
    
    # generate candidate adsorption sites
    adsorption_sites = {
        'top': [],
        'hollow': [],
        'bridge': []
    }
    
    # 1. Top sites: directly above the surface atoms (top end: +direction, bottom end: -direction, outward)
    #   if there is a vacancy, the top site directly above it is excluded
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
        # place directly above the surface atom, outward by the nearest-neighbour distance
        # compute in real distance, then convert to fractional coordinates (+ for the top end, - for the bottom end)
        top_z_real = surface_z * cif_data['cell_c'] + z_sign * nn_distance
        top_z = top_z_real / cif_data['cell_c']
        
        # normalize the coordinates taking periodic boundary conditions into account
        top_x, top_y, top_z = normalize_fractional_coords(atom['x'], atom['y'], top_z)
        
        adsorption_sites['top'].append({
            'x': top_x,
            'y': top_y,
            'z': top_z,
            'type': 'top',
            'base_atom': atom['label']
        })
    
    # 2. Hollow sites: use the a,b-plane coordinates of layers other than the surface layer
    # use only atoms in layers other than layer 1 (layer 1 is the surface layer)
    
    for layer_num, layer_info in layer_data['layer_info'].items():
        # exclude layer 1 (the surface layer)
        if layer_num == 1:
            continue
            
        # consider layers other than layer 1 (use only representative atoms of each layer)
        
        # select the representative atom of each layer (the first atom of the X,Y coordinate pattern)
        representative_atoms = []
        xy_pattern = layer_info['xy_pattern']
        
        # for each X,Y coordinate pattern, select all atoms (supports supercells)
        for xy_coord in xy_pattern:
            for atom in layer_data['atoms']:
                if (abs(atom['x'] - xy_coord[0]) < 1e-6 and 
                    abs(atom['y'] - xy_coord[1]) < 1e-6):
                    representative_atoms.append(atom)
                    # select all atoms with the same X,Y coordinate pattern (supports supercells)
        
        for atom in representative_atoms:
            # compute the distance to the nearest surface atom
            min_distance = float('inf')
            for surface_atom in surface_atoms:
                # compute the distance in the a,b plane taking periodic boundary conditions into account
                distance_ab = calculate_periodic_distance(
                    atom['x'], atom['y'], 
                    surface_atom['x'], surface_atom['y'],
                    cif_data['cell_a'], cif_data['cell_b'], cif_data['cell_gamma']
                )
                
                # compute the Z coordinate with the Pythagorean theorem
                # total distance = nn_distance, a,b-plane distance = distance_ab
                # Z distance = sqrt(nn_distance^2 - distance_ab^2)
                if distance_ab < nn_distance:
                    z_distance = math.sqrt(nn_distance**2 - distance_ab**2)
                    # top end: +direction from the surface (outward), bottom end: -direction from the surface (outward)
                    total_distance = surface_atom['z'] * cif_data['cell_c'] + z_sign * z_distance
                    if total_distance < min_distance:
                        min_distance = total_distance
            
            if min_distance != float('inf'):
                hollow_z = min_distance / cif_data['cell_c']
                
                # normalize the coordinates taking periodic boundary conditions into account
                hollow_x, hollow_y, hollow_z = normalize_fractional_coords(atom['x'], atom['y'], hollow_z)
                
                # debug information (only the first 5)
                if len(adsorption_sites['hollow']) < 5:
                    debug_print(f"  Hollow site: layer={layer_num}, base_atom=({atom['x']:.3f}, {atom['y']:.3f}), hollow=({hollow_x:.3f}, {hollow_y:.3f}, {hollow_z:.3f})")
                    # also show the distance to the surface atoms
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
    
    # 3. Bridge sites: midpoints of surface atoms
    # identify the neighbours of the surface atoms and compute the midpoints (neighbouring cells are also considered)
    debug_print(f"Start generating bridge sites: {len(surface_atoms)} surface atoms")
    bridge_count = 0
    
    for i, atom1 in enumerate(surface_atoms):
        for j, atom2 in enumerate(surface_atoms):
            if i == j:  # skip the same atom
                continue
                
            # compute the interatomic distance taking periodic boundary conditions into account
            distance = calculate_periodic_distance(
                atom1['x'], atom1['y'],
                atom2['x'], atom2['y'],
                cif_data['cell_a'], cif_data['cell_b'], cif_data['cell_gamma']
            )
            
            # compute the midpoint only for nearest neighbours (a looser condition)
            if distance <= nn_distance * 1.5:  # includes tolerance
                # compute the direction of the shortest distance from the result of calculate_periodic_distance
                # difference in fractional coordinates
                dx = atom2['x'] - atom1['x']
                dy = atom2['y'] - atom1['y']
                
                # decide the direction of the shortest distance with periodic boundary conditions (same logic as calculate_periodic_distance)
                dx_candidates = [dx, dx + 1, dx - 1]
                dy_candidates = [dy, dy + 1, dy - 1]
                
                dx = min(dx_candidates, key=abs)
                dy = min(dy_candidates, key=abs)
                
                # compute the midpoint
                bridge_x = atom1['x'] + dx / 2
                bridge_y = atom1['y'] + dy / 2
                
                # compute the Z coordinate with the Pythagorean theorem
                # distance from the midpoint to the nearest surface atom = distance/2
                # total distance = nn_distance, a,b-plane distance = distance/2
                # Z distance = sqrt(nn_distance^2 - (distance/2)^2)
                if distance/2 < nn_distance:
                    z_distance = math.sqrt(nn_distance**2 - (distance/2)**2)
                    # top end: +direction from the surface (outward), bottom end: -direction from the surface (outward)
                    bridge_z_real = surface_z * cif_data['cell_c'] + z_sign * z_distance
                    bridge_z = bridge_z_real / cif_data['cell_c']
                else:
                    # if the distance is too large, simply place outward by the nearest-neighbour distance
                    bridge_z_real = surface_z * cif_data['cell_c'] + z_sign * nn_distance
                    bridge_z = bridge_z_real / cif_data['cell_c']
                
                # normalize the coordinates taking periodic boundary conditions into account
                bridge_x, bridge_y, bridge_z = normalize_fractional_coords(bridge_x, bridge_y, bridge_z)
                
                bridge_count += 1
                if bridge_count <= 5:  # show the first 5 bridge sites
                    debug_print(f"  Bridge site {bridge_count}: {atom1['label']} - {atom2['label']}, distance {distance:.3f} A, coordinates ({bridge_x:.6f}, {bridge_y:.6f}, {bridge_z:.6f})")
                
                adsorption_sites['bridge'].append({
                    'x': bridge_x,
                    'y': bridge_y,
                    'z': bridge_z,
                    'type': 'bridge',
                    'base_atoms': [atom1['label'], atom2['label']],
                    'distance': distance
                })
    
    debug_print(f"Finished generating bridge sites: {bridge_count} generated")
    
    # merge duplicate sites (merge sites of different types with close coordinates)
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
    """Select adatoms deterministically from the adsorption sites.

    - priority order: top > hollow > bridge
    - sites are sorted ascending by the rounded x,y order
    - distance constraint: minimum adatom-adatom distance >= min_factor * nn_distance
    """
    if desired_count <= 0:
        return []

    nn_distance = adsorption_data['nn_distance']
    threshold = max(0.0, float(min_factor)) * nn_distance

    # put all sites in a deterministic order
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

    # top sites directly above a vacancy are already excluded at generation, but remove them again just in case
    vacancy_positions = adsorption_data.get('vacancy_positions', [])
    def is_vacancy_xy(x, y, tol=1e-6):
        for vac in vacancy_positions:
            dx = min(abs(x - vac['x']), 1 - abs(x - vac['x']))
            dy = min(abs(y - vac['y']), 1 - abs(y - vac['y']))
            if dx < tol and dy < tol:
                return True
        return False
    all_sites = [info for info in all_sites if not (info['type'] == 'top' and is_vacancy_xy(info['site']['x'] % 1.0, info['site']['y'] % 1.0))]

    # greedy selection from the beginning so that the distance constraint is satisfied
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
        print(f"adatom selection: target {desired_count} atoms, but only {len(selected)} selected (short because of the distance constraint)")

    return selected

def write_cif_file(filename, cif_data, original_content):
    """Save the supercell as a CIF file (using pymatgen)"""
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
    """Generate a CIF file in which atoms of the specified element are placed at the adsorption sites"""
    with open(filename, 'w') as f:
        # header information
        f.write("# generated using pymatgen\n")
        f.write(f"data_Pt_with_{element_symbol}\n")
        f.write("_symmetry_space_group_name_H-M   'P 1'\n")
        
        # cell parameters
        f.write(f"_cell_length_a   {cif_data['cell_a']:.8f}\n")
        f.write(f"_cell_length_b   {cif_data['cell_b']:.8f}\n")
        f.write(f"_cell_length_c   {cif_data['cell_c']:.8f}\n")
        f.write(f"_cell_angle_alpha   {cif_data['cell_alpha']:.8f}\n")
        f.write(f"_cell_angle_beta   {cif_data['cell_beta']:.8f}\n")
        f.write(f"_cell_angle_gamma   {cif_data['cell_gamma']:.8f}\n")
        f.write("_symmetry_Int_Tables_number   1\n")
        f.write(f"_chemical_formula_structural   Pt{element_symbol}\n")
        
        # count the oxygen atoms
        total_adsorbates = sum(len(sites) for sites in adsorption_data['adsorption_sites'].values())
        total_atoms = len(cif_data['atoms']) + total_adsorbates
        f.write(f"_chemical_formula_sum   Pt{len(cif_data['atoms'])}{element_symbol}{total_adsorbates}\n")
        
        # compute the cell volume (approximate)
        cell_volume = cif_data['cell_a'] * cif_data['cell_b'] * cif_data['cell_c']
        f.write(f"_cell_volume   {cell_volume:.8f}\n")
        f.write(f"_cell_formula_units_Z   {total_atoms}\n")
        
        # add the adsorption site information as comments
        f.write(f"# Nearest neighbor distance: {adsorption_data['nn_distance']:.3f} Å\n")
        f.write(f"# Surface layer: {adsorption_data['surface_layer']}\n")
        for site_type, sites in adsorption_data['adsorption_sites'].items():
            f.write(f"# {site_type.capitalize()} sites: {len(sites)}\n")
        
        # symmetry information
        f.write("loop_\n")
        f.write(" _symmetry_equiv_pos_site_id\n")
        f.write(" _symmetry_equiv_pos_as_xyz\n")
        f.write("  1  'x, y, z'\n")
        
        # header of the atomic coordinates
        f.write("loop_\n")
        f.write(" _atom_site_type_symbol\n")
        f.write(" _atom_site_label\n")
        f.write(" _atom_site_symmetry_multiplicity\n")
        f.write(" _atom_site_fract_x\n")
        f.write(" _atom_site_fract_y\n")
        f.write(" _atom_site_fract_z\n")
        f.write(" _atom_site_occupancy\n")
        
        # write the original atoms
        for atom in cif_data['atoms']:
            # get the element symbol (extracted from the label, or default Pt)
            element = 'Pt'  # default
            if 'element' in atom:
                element = atom['element']
            elif 'type' in atom:
                element = atom['type']
            elif atom['label'].startswith('Pt'):
                element = 'Pt'
            
            f.write(f" {element}  {atom['label']:<4}  1  {atom['x']:>10.6f}  {atom['y']:>10.6f}  {atom['z']:>10.6f}  1.0\n")
        
        # add the adsorbate atoms
        # get the labels of the original atoms to avoid duplicates
        existing_labels = {atom['label'] for atom in cif_data['atoms']}
        ads_counter = 1
        for site_type, sites in adsorption_data['adsorption_sites'].items():
            for site in sites:
                # generate a non-duplicate label (a prefix is used to clearly distinguish the adsorbate atoms)
                while True:
                    ads_label = f"{element_symbol}_ads_{ads_counter}"
                    if ads_label not in existing_labels:
                        existing_labels.add(ads_label)
                        break
                    ads_counter += 1
                f.write(f" {element_symbol}  {ads_label:<8}  1  {site['x']:>10.6f}  {site['y']:>10.6f}  {site['z']:>10.6f}  1.0  # {site_type.upper()} SITE\n")
                ads_counter += 1

def write_adsorption_sites_txt(filename, adsorption_data, selected_sites=None, mirrored_selected_sites=None):
    """Save the information of adsorption sites / surface atoms / vacancies / selected adatoms as a txt file"""
    with open(filename, 'w') as f:
        f.write("# Adsorption site coordinate information\n")
        f.write(f"# Generated at: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"# Nearest-neighbour distance: {adsorption_data['nn_distance']:.3f} A\n")
        f.write(f"# Surface layer: layer {adsorption_data['surface_layer']}\n")
        f.write(f"# Cell parameters: a={adsorption_data['cell_a']:.3f}, b={adsorption_data['cell_b']:.3f}, c={adsorption_data['cell_c']:.3f} A\n")
        f.write("\n")

        # list of surface atoms (layer with the minimum Z)
        try:
            atoms = adsorption_data.get('atoms', [])
            if atoms:
                min_z = min(a['z'] for a in atoms)
                surface_atoms = [a for a in atoms if abs(a['z'] - min_z) < 1e-6]
                f.write(f"# List of surface atoms ({len(surface_atoms)})\n")
                f.write("# label | x(frac) | y(frac) | z(frac)\n")
                for a in surface_atoms:
                    f.write(f"{a['label']:<8} | {a['x']:8.6f} | {a['y']:8.6f} | {a['z']:8.6f}\n")
                f.write("\n")
        except Exception:
            pass

        # list of vacancies
        vacs = adsorption_data.get('vacancy_positions', []) or []
        f.write(f"# List of vacancies (VACANCY) ({len(vacs)})\n")
        f.write("# label | x(frac) | y(frac) | z(frac)\n")
        for v in vacs:
            lbl = v.get('label', '-')
            f.write(f"{lbl:<8} | {v['x']:8.6f} | {v['y']:8.6f} | {v['z']:8.6f}\n")
        f.write("\n")
        
        # output the information of each site type (all candidates)
        for site_type, sites in adsorption_data['adsorption_sites'].items():
            f.write(f"# {site_type.upper()} SITES ({len(sites)})\n")
            f.write("# site number | X (fractional) | Y (fractional) | Z (fractional) | X (A) | Y (A) | Z (A) | additional info\n")
            f.write("-" * 100 + "\n")
            
            for i, site in enumerate(sites, 1):
                # convert the fractional coordinates to real coordinates
                x_angstrom = site['x'] * adsorption_data['cell_a']
                y_angstrom = site['y'] * adsorption_data['cell_b']
                z_angstrom = site['z'] * adsorption_data['cell_c']
                
                # generate the additional information
                extra_info = ""
                if site_type == 'top':
                    extra_info = f"base_atom={site['base_atom']}"
                elif site_type == 'hollow':
                    extra_info = f"base_layer={site['base_layer']}"
                elif site_type == 'bridge':
                    extra_info = f"base_atoms={site['base_atoms'][0]}-{site['base_atoms'][1]}, distance={site['distance']:.3f}Å"
                
                # for merged sites, show the additional information
                if 'merged_types' in site and len(site['merged_types']) > 1:
                    extra_info += f" (merged: {', '.join(site['merged_types'])})"
                
                f.write(f"{i:3d} | {site['x']:10.6f} | {site['y']:10.6f} | {site['z']:10.6f} | {x_angstrom:8.3f} | {y_angstrom:8.3f} | {z_angstrom:8.3f} | {extra_info}\n")
            
            f.write("\n")
        
        # list of selected adatoms (if needed)
        if selected_sites:
            f.write("# List of selected adatoms\n")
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
            f.write("# List of mirrored adatoms (top side)\n")
            f.write("# idx | type | x(frac) | y(frac) | z(frac)\n")
            for i, (stype, s) in enumerate(mirrored_selected_sites, 1):
                f.write(f"{i:3d} | {stype:<6} | {s['x']:8.6f} | {s['y']:8.6f} | {s['z']:8.6f}\n")
            f.write("\n")

        # statistics
        f.write("# Statistics\n")
        f.write("-" * 50 + "\n")
        total_sites = sum(len(sites) for sites in adsorption_data['adsorption_sites'].values())
        f.write(f"Total number of adsorption sites: {total_sites}\n")
        for site_type, sites in adsorption_data['adsorption_sites'].items():
            f.write(f"{site_type.capitalize()} sites: {len(sites)}\n")
        
        # statistics of merged sites
        merged_count = 0
        for sites in adsorption_data['adsorption_sites'].values():
            for site in sites:
                if 'merged_types' in site and len(site['merged_types']) > 1:
                    merged_count += 1
        
        if merged_count > 0:
            f.write(f"Merged sites: {merged_count}\n")
        
        # coordinate ranges
        f.write("\n# Coordinate ranges\n")
        f.write("-" * 50 + "\n")
        all_sites = []
        for sites in adsorption_data['adsorption_sites'].values():
            all_sites.extend(sites)
        
        if all_sites:
            x_coords = [site['x'] for site in all_sites]
            y_coords = [site['y'] for site in all_sites]
            z_coords = [site['z'] for site in all_sites]
            
            f.write(f"X range: {min(x_coords):.6f} - {max(x_coords):.6f}\n")
            f.write(f"Y range: {min(y_coords):.6f} - {max(y_coords):.6f}\n")
            f.write(f"Z range: {min(z_coords):.6f} - {max(z_coords):.6f}\n")

def write_structure_annotation_txt(filename: str,
                                   struct_like: dict,
                                   adsorption_like: dict = None,
                                   layer_like: dict = None,
                                   element_adsorbate: str = None):
    """Organize, for a candidate structure, the per-atom classification (SURFACE/BULK), adatoms (top/hollow/bridge) and layer positions, and write them to a TXT file.

    Args:
        filename: output path
        struct_like: dict containing 'atoms' and the cell information (substrate of the candidate structure)
        adsorption_like: dict containing 'adsorption_sites' (adatom position information). Optional
        layer_like: dict containing 'layer_info' (layer information). If omitted, estimated from struct_like
        element_adsorbate: adsorbate element symbol (for display). Optional
    """
    try:
        atoms = struct_like.get('atoms', []) or []
        cell_a = struct_like.get('cell_a')
        cell_b = struct_like.get('cell_b')
        cell_c = struct_like.get('cell_c')
        cell_alpha = struct_like.get('cell_alpha')
        cell_beta = struct_like.get('cell_beta')
        cell_gamma = struct_like.get('cell_gamma')

        # decide the layer information
        layers_data = (layer_like or {})
        if not layers_data.get('layer_info') and struct_like.get('layer_info'):
            layers_data = struct_like

        # get the minimum and maximum Z for the surface/bulk classification (supports both-end surfaces with a vacuum layer)
        min_z = None
        max_z = None
        if atoms:
            min_z = min(a['z'] for a in atoms)
            max_z = max(a['z'] for a in atoms)
        z_tol = 1e-6

        # collect the adatom information
        ad_sites = {'top': [], 'hollow': [], 'bridge': []}
        if adsorption_like and isinstance(adsorption_like.get('adsorption_sites'), dict):
            for t in ['top', 'hollow', 'bridge']:
                for s in adsorption_like['adsorption_sites'].get(t, []) or []:
                    ad_sites[t].append(s)

        with open(filename, 'w', encoding='utf-8') as f:
            # header
            f.write("# Structure annotation report\n")
            f.write(f"# Generated at: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            if element_adsorbate:
                f.write(f"# Adsorbate element: {element_adsorbate}\n")
            f.write("\n")

            # cell information
            if cell_a is not None:
                f.write("# Cell information\n")
                f.write(f"a={cell_a:.6f}, b={cell_b:.6f}, c={cell_c:.6f} (Å)\n")
                f.write(f"alpha={cell_alpha:.3f}, beta={cell_beta:.3f}, gamma={cell_gamma:.3f} (deg)\n\n")

            # layer information
            if layers_data.get('layer_info'):
                f.write("# Layer information\n")
                info = layers_data['layer_info']
                try:
                    total_layers = len(info)
                except Exception:
                    total_layers = 0
                f.write(f"Total number of layers (pattern basis): {total_layers}\n")
                for lnum, linf in sorted(info.items()):
                    f.write(f"  Layer {lnum}: z={linf.get('z_coordinate', 0.0):.6f}, atoms={linf.get('atom_count', 0)}\n")
                f.write("\n")

            # per-atom classification table
            f.write("# Atom classification (substrate)\n")
            f.write("# idx | label | element | x(frac) | y(frac) | z(frac) | class | layer\n")
            for i, a in enumerate(atoms, 1):
                element = a.get('type') or ('Pt' if str(a.get('label','')).startswith('Pt') else '')
                layer_num = a.get('layer_number', '-')
                is_bottom_surface = (min_z is not None and abs(a['z'] - min_z) < z_tol)
                is_top_surface = (max_z is not None and abs(a['z'] - max_z) < z_tol)
                atom_class = 'SURFACE' if (is_bottom_surface or is_top_surface or a.get('is_surface')) else 'BULK'
                f.write(f"{i:4d} | {a.get('label','-'):<8} | {element:<2} | {a['x']:8.6f} | {a['y']:8.6f} | {a['z']:8.6f} | {atom_class:<7} | {layer_num}\n")
            f.write("\n")

            # vacancies (if kept): record not only the bottom (min_z) but also the top (max_z) side
            vacs_raw = struct_like.get('vacancy_positions', []) or []
            # copy the existing records and normalize
            vacs = []
            for v in vacs_raw:
                vacs.append({'label': v.get('label','-'), 'x': float(v['x']) % 1.0, 'y': float(v['y']) % 1.0, 'z': float(v['z'])})
            # synthesize mirrored vacancies on the top side (same XY at z=max_z). Do not add duplicates if a z close to max_z already exists
            if vacs and max_z is not None:
                for v in vacs_raw:
                    vx = float(v['x']) % 1.0
                    vy = float(v['y']) % 1.0
                    already_has_top = any((abs(vx - vv['x']) < z_tol and abs(vy - vv['y']) < z_tol and abs(vv['z'] - max_z) < z_tol) for vv in vacs)
                    if not already_has_top:
                        vacs.append({'label': (v.get('label') + '_T') if v.get('label') else '-', 'x': vx, 'y': vy, 'z': max_z})
            f.write(f"# Vacancy (VACANCY) record: {len(vacs)} entries\n")
            if vacs:
                f.write("# label | x(frac) | y(frac) | z(frac)\n")
                for v in vacs:
                    f.write(f"{v.get('label','-'):<8} | {v['x']:8.6f} | {v['y']:8.6f} | {v['z']:8.6f}\n")
            f.write("\n")

            # adatom table
            total_ads = sum(len(ad_sites[t]) for t in ad_sites)
            f.write(f"# adatom (adsorbed atom) positions: total {total_ads}\n")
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

            # summary
            f.write("# Summary\n")
            num_surface = sum(1 for a in atoms if ((min_z is not None and abs(a['z'] - min_z) < z_tol) or (max_z is not None and abs(a['z'] - max_z) < z_tol) or a.get('is_surface')))
            f.write(f"Number of substrate atoms: {len(atoms)} (SURFACE={num_surface}, BULK={len(atoms)-num_surface})\n")
            f.write(f"Number of adatoms: {total_ads}\n")
    except Exception as e:
        try:
            with open(filename, 'w', encoding='utf-8') as f:
                f.write(f"Error while writing the annotation: {e}\n")
        except Exception:
            pass

def generate_output_filename(input_cif, nx, ny, nz):
    """Generate the output file name automatically"""
    input_path = Path(input_cif)
    stem = input_path.stem
    
    # simple naming: only the supercell size
    suffix = f"_{nx}x{ny}x{nz}.cif"
    return str(Path(OUTPUT_DIR) / f"{stem}{suffix}")

def generate_adsorbate_filename(base_filename, ads_element):
    """Generate a file name that includes the adsorbate atom"""
    base_path = Path(base_filename)
    stem = base_path.stem
    # simple naming: original name + _<element>.cif
    suffix = f"_{ads_element}.cif"
    return str(base_path.parent / f"{stem}{suffix}")

def show_help():
    """Print the help message"""
    print("Script that converts a CIF file into a supercell")
    print()
    print("Usage:")
    print("1. Command-line arguments:")
    print("   python MakeSurface.py [input_cif] [nx] [ny] [nz] [output_cif] [adsorbate_element?]")
    print("   Example: python MakeSurface.py ../cif/Pt_mp-126_(1_1_1).cif 2 2 1 ../output/out.cif O")
    print("   Note: the adsorbate atom is optional. If omitted, ADSORBATE_ELEMENT of the settings is used; if 'auto', it is inferred from the input CIF")
    print()
    print("2. Settings inside the script:")
    print("   Specify the parameters in the settings section of the script. Setting ADSORBATE_ELEMENT to anything other than 'auto' specifies the adsorbate explicitly")
    print()
    print("3. Show help:")
    print("   python MakeSurface.py --help or python MakeSurface.py -h")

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
    """Apply the minimum-image convention to a 2D fractional-coordinate difference and fold it into [-0.5,0.5)"""
    if abs(dx) > 0.5:
        dx = dx - math.copysign(1.0, dx)
    if abs(dy) > 0.5:
        dy = dy - math.copysign(1.0, dy)
    return dx, dy

def _collect_surface_context_atoms(struct_like: dict, z_tol: float = 1e-6):
    """From the substrate atom array, extract and return the bottom (min Z) and top (max Z) layers.

    - adatoms are not included (only struct_like['atoms'])
    - returns [{x,y,z,kind}] (fractional coordinates); kind='SUB' at both ends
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
    """Build a graph-invariant signature from the relative arrangement of surface atoms (substrate) + vacancies + adatoms.

    - use distance-based features (degree histogram, distance bins) so that it is invariant to translation and (in-plane) rotation
    - evaluate distances with the PBC minimum image
    - node kinds: 'SUB' (substrate surface atom), 'VAC' (pseudo-node of a vacancy), 'AD_top', 'AD_hollow', 'AD_bridge' (adatom)
    - duplicate detection is done only within each site type (top/hollow/bridge)
    """
    # 1) build the node set
    nodes = []  # [{'x','y','z','kind'}]
    nodes.extend(_collect_surface_context_atoms(struct_like))

    # vacancies (pseudo-nodes)
    for v in struct_like.get('vacancy_positions', []) or []:
        nodes.append({'x': (v['x'] % 1.0), 'y': (v['y'] % 1.0), 'z': (v['z'] % 1.0), 'kind': 'VAC'})

    # adatoms (only the sites included in the current candidate): only the bottom (min z) side is used
    ads = struct_like.get('adsorption_sites', {}) or {}
    # estimate the bottom/top surface z (use SUB if present, otherwise estimate from the adatoms)
    min_surface_z = None
    max_surface_z = None
    try:
        sub_nodes = [n for n in nodes if n.get('kind') == 'SUB']
        if sub_nodes:
            min_surface_z = min(n['z'] for n in sub_nodes)
            max_surface_z = max(n['z'] for n in sub_nodes)
        else:
            # fallback for the case with no SUB
            all_ads_z = [s.get('z', 0.0) % 1.0 for t in ['top','hollow','bridge'] for s in (ads.get(t, []) or [])]
            if all_ads_z:
                min_surface_z = min(all_ads_z)
                max_surface_z = max(all_ads_z)
    except Exception:
        pass
    z_tol = 1e-6
    
    # add the adatoms for each site type (keeping the site type information)
    for t in ['top', 'hollow', 'bridge']:
        for s in ads.get(t, []) or []:
            z_s = (s['z'] % 1.0)
            # make all adatoms nodes (the bottom/top mirror is done before output, so both are included)
            nodes.append({
                'x': (s['x'] % 1.0), 
                'y': (s['y'] % 1.0), 
                'z': z_s, 
                'kind': f'AD_{t}'  # distinguish the site type
            })

    # add BULK nodes (bulk atoms): substrate atoms other than the bottom/top surface atoms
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

    # fallback when there are too few nodes
    if len(nodes) <= 1:
        kind_counts = {}
        for n in nodes:
            kind_counts[n['kind']] = kind_counts.get(n['kind'], 0) + 1
        return ('TRIVIAL', tuple(sorted(kind_counts.items())))

    # 2) 3D distance metric (build the metric matrix from the vectors a, b, c)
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
            
            # build the 3D metric matrix
            g11 = float(np.dot(a_vec, a_vec))  # a.a
            g12 = float(np.dot(a_vec, b_vec))  # a.b
            g13 = float(np.dot(a_vec, c_vec))  # a.c
            g22 = float(np.dot(b_vec, b_vec))  # b.b
            g23 = float(np.dot(b_vec, c_vec))  # b.c
            g33 = float(np.dot(c_vec, c_vec))  # c.c
        except Exception:
            # fallback (orthogonal approximation)
            a = float(struct_like.get('cell_a') or 1.0)
            b = float(struct_like.get('cell_b') or 1.0)
            c = float(struct_like.get('cell_c') or 1.0)
            g11, g12, g13 = a*a, 0.0, 0.0
            g22, g23, g33 = b*b, 0.0, c*c

        def squared_distance_3d_min_image(dx: float, dy: float, dz: float) -> float:
            """Return the 3D minimum-image distance (squared)"""
            best = float('inf')
            # translation search taking the 3D periodic boundaries into account
            for m in (-1.0, 0.0, 1.0):
                for n in (-1.0, 0.0, 1.0):
                    for p in (-1.0, 0.0, 1.0):
                        ux = dx + m
                        uy = dy + n
                        uz = dz + p
                        # distance computation with the 3D metric
                        d2 = (g11*ux*ux + g22*uy*uy + g33*uz*uz + 
                              2.0*g12*ux*uy + 2.0*g13*ux*uz + 2.0*g23*uy*uz)
                        if d2 < best:
                            best = d2
            return best

        return squared_distance_3d_min_image

    squared_distance_3d_min_image = _build_3d_metric_and_min_image()

    # 3) scale setting (based on the nearest-neighbour distance)
    nn = float(struct_like.get('nn_distance', 0.0) or 0.0)
    if nn <= 0:
        # if the known nearest-neighbour distance is absent, fall back according to the number of substrate atoms
        nn = 1.0
    r_cut = max(0.1, r_cut_scale * nn)
    bin_w = max(0.005, bin_width_scale * nn)

    # 4) graph construction (edges where the minimum-image distance <= r_cut)
    degree_hist = {}
    dist_hist = {}

    # initialize the degrees
    for n in nodes:
        degree_hist.setdefault(n['kind'], {})

    # evaluate all pairs
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            ni, nj = nodes[i], nodes[j]
            dx = (nj['x'] - ni['x'])
            dy = (nj['y'] - ni['y'])
            dz = (nj['z'] - ni['z'])
            rij = math.sqrt(squared_distance_3d_min_image(dx, dy, dz))
            if 0 < rij <= r_cut:
                # degree count
                di = degree_hist[ni['kind']].get('d', 0)
                dj = degree_hist[nj['kind']].get('d', 0)
                degree_hist[ni['kind']]['d'] = di + 1
                degree_hist[nj['kind']]['d'] = dj + 1
                # distance bins
                pair = tuple(sorted((ni['kind'], nj['kind'])))
                b = int(math.floor(rij / bin_w))
                dist_hist.setdefault(pair, {})
                dist_hist[pair][b] = dist_hist[pair].get(b, 0) + 1

    # 4) build the signature (translation/rotation invariant: distance-based)
    degree_tuple = tuple(sorted((k, tuple(sorted(v.items()))) for k, v in degree_hist.items()))
    dist_tuple = tuple(sorted((pair, tuple(sorted(bins.items()))) for pair, bins in dist_hist.items()))
    counts_tuple = tuple(sorted(
        (k, len([1 for n in nodes if n['kind'] == k])) for k in {'SUB','VAC','BULK','AD_top','AD_hollow','AD_bridge'}
    ))
    return ('GRAPH_SIG', counts_tuple, degree_tuple, dist_tuple, bin_w)

def print_graph_signature(graph_sig, k_vac, k_ad, vac_idx, ad_idx, verbose=True, saved_path: str = None, adatom_sites: list = None):
    """Print the graph-based signature in a readable form.

    If saved_path is given, its save path is also shown.
    If adatom_sites is given, the site types of the adatoms are also shown.
    """
    if not verbose:
        return
    
    header = f"  [signature] k_vac={k_vac}, k_ad={k_ad}, vac_idx={vac_idx}, ad_idx={ad_idx}"
    if saved_path:
        header += f" | saved: {saved_path}"
    print(header)
    
    # print the adatom site type information
    if adatom_sites and k_ad > 0:
        print(f"    adatom site types:")
        for i, (site_type, site) in enumerate(adatom_sites, 1):
            print(f"      adatom{i}: {site_type} (x={site['x']:.3f}, y={site['y']:.3f})")
    
    if graph_sig[0] == 'TRIVIAL':
        print(f"    kind: TRIVIAL")
        print(f"    content: {graph_sig[1]}")
    elif graph_sig[0] == 'GRAPH_SIG':
        counts_tuple, degree_tuple, dist_tuple, bin_w = graph_sig[1], graph_sig[2], graph_sig[3], graph_sig[4]
        
        print(f"    kind: GRAPH_SIG")
        print(f"    node counts: {dict(counts_tuple)}")
        
        print(f"    degree distribution:")
        for kind, degree_items in degree_tuple:
            print(f"      {kind}: {dict(degree_items)}")
        
        print(f"    distance distribution:")
        for pair, bins in dist_tuple:
            print(f"      {pair}: {dict(bins)}")
            # show the actual distance range of each bin
            for bin_idx, count in sorted(bins):
                min_dist = bin_idx * bin_w
                max_dist = (bin_idx + 1) * bin_w
                print(f"        bin {bin_idx}: {count} (distance {min_dist:.3f}-{max_dist:.3f})")
    
    print()  # blank line

def save_graph_signature_to_file(graph_sig, k_vac, k_ad, vac_idx, ad_idx, output_dir, base_stem, adatom_sites: list = None):
    """Save the graph-based signature to a file"""
    if not SAVE_GRAPH_SIGNATURES_TO_FILE:
        return
    
    # generate the file name
    filename = f"{base_stem}_signatures_v{k_vac}_a{k_ad}.txt"
    filepath = Path(output_dir) / filename
    
    # append to the file
    with open(filepath, 'a', encoding='utf-8') as f:
        f.write(f"# structure: k_vac={k_vac}, k_ad={k_ad}, vac_idx={vac_idx}, ad_idx={ad_idx}\n")
        
        # print the adatom site type information
        if adatom_sites and k_ad > 0:
            f.write(f"adatom site types:\n")
            for i, (site_type, site) in enumerate(adatom_sites, 1):
                f.write(f"  adatom{i}: {site_type} (x={site['x']:.3f}, y={site['y']:.3f})\n")
        
        if graph_sig[0] == 'TRIVIAL':
            f.write(f"kind: TRIVIAL\n")
            f.write(f"content: {graph_sig[1]}\n")
        elif graph_sig[0] == 'GRAPH_SIG':
            counts_tuple, degree_tuple, dist_tuple, bin_w = graph_sig[1], graph_sig[2], graph_sig[3], graph_sig[4]
            
            f.write(f"kind: GRAPH_SIG\n")
            f.write(f"node counts: {dict(counts_tuple)}\n")
            
            f.write(f"degree distribution:\n")
            for kind, degree_items in degree_tuple:
                f.write(f"  {kind}: {dict(degree_items)}\n")
            
            f.write(f"distance distribution:\n")
            for pair, bins in dist_tuple:
                f.write(f"  {pair}: {dict(bins)}\n")
                # show the actual distance range of each bin
                for bin_idx, count in sorted(bins):
                    min_dist = bin_idx * bin_w
                    max_dist = (bin_idx + 1) * bin_w
                    f.write(f"    bin {bin_idx}: {count} (distance {min_dist:.3f}-{max_dist:.3f})\n")
        
        f.write("\n")  # blank line

def save_duplication_stats_to_file(pair_stats, total_saved, total_skipped, output_dir, base_stem, max_vac_count, max_adatom_count):
    """Save the duplicate-removal statistics to a txt file"""
    if not OUTPUT_DUPLICATION_STATS_TXT:
        return
    
    # generate the file name
    filename = f"{base_stem}_duplication_stats.txt"
    filepath = Path(output_dir) / filename
    
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write("# Duplicate-removal statistics report\n")
        f.write(f"# Generated at: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"# Maximum number of vacancies: {max_vac_count}\n")
        f.write(f"# Maximum number of adatoms: {max_adatom_count}\n")
        f.write("\n")
        
        # candidate structures and skip statistics by count
        f.write("="*60 + "\n")
        f.write("Candidate structures and skip statistics by count\n")
        f.write("="*60 + "\n")
        for kv, ka in sorted(pair_stats.keys()):
            st = pair_stats[(kv, ka)]
            attempted = st['attempted']
            saved = st['saved']
            skipped = st['skipped']
            rate = (skipped / attempted * 100.0) if attempted > 0 else 0.0
            f.write(f"k_vac={kv}, k_ad={ka}: candidates {attempted}, saved {saved}, skipped {skipped}, skip rate {rate:.1f}%\n")
        
        f.write("\n")
        
        # overall duplicate-removal statistics
        f.write("="*60 + "\n")
        f.write("Overall duplicate-removal statistics\n")
        f.write("="*60 + "\n")
        f.write(f"Total number of saved structures: {total_saved}\n")
        f.write(f"Total number of skipped structures: {total_skipped}\n")
        if total_saved + total_skipped > 0:
            f.write(f"Overall duplicate rate: {total_skipped/(total_saved+total_skipped)*100:.1f}%\n")
        f.write("="*60 + "\n")
        
        # detailed statistics
        f.write("\n# Detailed statistics\n")
        f.write("-"*60 + "\n")
        
        # statistics by number of vacancies
        f.write("Statistics by number of vacancies:\n")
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
            f.write(f"  {kv} vacancies: candidates {attempted}, saved {saved}, skipped {skipped}, skip rate {rate:.1f}%\n")
        
        f.write("\n")
        
        # statistics by number of adatoms
        f.write("Statistics by number of adatoms:\n")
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
            f.write(f"  {ka} adatoms: candidates {attempted}, saved {saved}, skipped {skipped}, skip rate {rate:.1f}%\n")
        
        f.write("\n")
        
        # efficiency indicators
        f.write("# Efficiency indicators\n")
        f.write("-"*60 + "\n")
        if total_saved + total_skipped > 0:
            efficiency = (total_saved / (total_saved + total_skipped)) * 100.0
            f.write(f"Structure generation efficiency: {efficiency:.1f}% (saved structures / total candidate structures)\n")
            f.write(f"Duplicate detection efficiency: {total_skipped/(total_saved+total_skipped)*100:.1f}% (skipped structures / total candidate structures)\n")
        
        # settings
        f.write("\n# Settings\n")
        f.write("-"*60 + "\n")
        f.write(f"Graph signature output: {'enabled' if PRINT_GRAPH_SIGNATURES else 'disabled'}\n")
        f.write(f"Graph signature file saving: {'enabled' if SAVE_GRAPH_SIGNATURES_TO_FILE else 'disabled'}\n")
        f.write(f"Detailed duplicate statistics display: {'enabled' if PRINT_DUP_STATS_PER_COMBO else 'disabled'}\n")
        f.write(f"Detailed debug output: {'enabled' if DEBUG_VERBOSE else 'disabled'}\n")

def calculate_enumeration_statistics(base_struct_after_trim, max_vac_count, max_adatom_count,
                                     enum_max_vac, enum_max_ads, dedup_digits, verbose=True):
    """Compute the statistics of exhaustive generation"""
    import itertools
    
    # identify the surface
    surface = identify_surface_atoms_by_side(base_struct_after_trim, 'top', SURFACE_THRESHOLD) if IDENTIFY_SURFACE else base_struct_after_trim
    labels, label_coords = _list_surface_atom_labels_and_coords(surface)
    
    if verbose:
        print(f"Statistics: {len(labels)} surface atoms")
    
    # statistics of the vacancy combinations
    vacancy_stats = {}
    total_vacancy_combos = 0
    
    for k_vac in range(0, max(0, int(max_vac_count)) + 1):
        if k_vac == 0:
            vacancy_stats[k_vac] = 1  # 0 vacancies means exactly one way
            total_vacancy_combos += 1
        else:
            all_labels_sorted = sorted(labels)
            total_combos = len(list(itertools.combinations(all_labels_sorted, k_vac)))
            limited_combos = min(total_combos, enum_max_vac)
            vacancy_stats[k_vac] = limited_combos
            total_vacancy_combos += limited_combos
            
            if verbose and total_combos > enum_max_vac:
                print(f"  {k_vac} vacancies: total combinations {total_combos} -> after limit {limited_combos}")
    
    # statistics of the adatom combinations (approximate)
    # the actual number of adsorption sites depends on the vacancy pattern, so the maximum is estimated
    max_adatom_combos = {}
    total_adatom_combos = 0
    
    for k_ad in range(0, max(0, int(max_adatom_count)) + 1):
        if k_ad == 0:
            max_adatom_combos[k_ad] = 1  # 0 adatoms means exactly one way
            total_adatom_combos += 1
        else:
            # approximation: assume about twice as many adsorption sites as surface atoms
            estimated_sites = len(labels) * 2
            total_combos = len(list(itertools.combinations(range(estimated_sites), k_ad)))
            limited_combos = min(total_combos, enum_max_ads)
            max_adatom_combos[k_ad] = limited_combos
            total_adatom_combos += limited_combos
    
    # estimate of the total number of structures
    if ENFORCE_EQUAL_ADATOM_AND_VACANCY:
        # sum only k_vac == k_ad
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
    """Print the statistics"""
    print("\n" + "="*60)
    print("Exhaustive generation statistics")
    print("="*60)
    print(f"Number of surface atoms: {stats['surface_atoms']} atoms")
    print(f"Maximum number of vacancies: {max(stats['vacancy_stats'].keys())} vacancies")
    print(f"Maximum number of adatoms: {max(stats['max_adatom_combos'].keys())} adatoms")
    print()
    
    print("Vacancy combination statistics:")
    print("-" * 30)
    for k_vac, count in stats['vacancy_stats'].items():
        print(f"  {k_vac} vacancies: {count} ways")
    print(f"  Total number of vacancy combinations: {stats['total_vacancy_combos']} ways")
    print()
    
    print("Adatom combination statistics (approximate):")
    print("-" * 30)
    for k_ad, count in stats['max_adatom_combos'].items():
        print(f"  {k_ad} adatoms: {count} ways (upper limit)")
    print(f"  Total number of adatom combinations: {stats['total_adatom_combos']} ways (upper limit)")
    print()
    
    print("Estimated total number of structures:")
    print("-" * 30)
    print(f"  Maximum total number of structures: {stats['total_structures_estimate']} structures")
    print(f"  Limit settings: {stats['enum_max_vac']} per type for vacancies, {stats['enum_max_ads']} per type for adatoms")
    print()
    
    print("="*60)

def enumerate_surface_states(base_struct_after_trim, output_cif, ads_element,
                             max_vac_count, max_adatom_count,
                             min_distance_factor, enum_max_vac, enum_max_ads, dedup_digits,
                             mirror_both=True, verbose=True, create_structures=True, show_stats=True):
    # compute and show the statistics
    if show_stats:
        stats = calculate_enumeration_statistics(
            base_struct_after_trim, max_vac_count, max_adatom_count,
            enum_max_vac, enum_max_ads, dedup_digits, verbose
        )
        print_enumeration_statistics(stats)
    
    # compute the nn distance only once and reuse it, as it is fixed regardless of the vacancy application
    nn_base = calculate_nearest_neighbor_distance(base_struct_after_trim, verbose=False)
    
    # overall duplicate-removal statistics
    total_saved = 0
    total_skipped = 0
    # aggregation per (k_vac, k_ad)
    pair_stats = {}
    
    # if no structures are created, compute only the duplicate-removal statistics
    if not create_structures:
        if verbose:
            print("Computing duplicate-removal statistics...")
    # prepare the base save location for the statistics output (structure files are not generated)
        base_stem = Path(output_cif).stem
        candidates_root = Path(OUTPUT_DIR) / base_stem
        statistics_dir = candidates_root / "stats"
        os.makedirs(statistics_dir, exist_ok=True)
        
        # identify the surface
        surface = identify_surface_atoms_by_side(base_struct_after_trim, 'top', SURFACE_THRESHOLD) if IDENTIFY_SURFACE else base_struct_after_trim
        labels, label_coords = _list_surface_atom_labels_and_coords(surface)
        
        import itertools
        
        # generate the vacancy combinations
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
                print(f"Duplicate statistics: vacancy count k={k_vac}, {len(vac_combos)} candidate combinations")
            
            for vac_idx, vac_labels in enumerate(vac_combos, start=1):
                # apply the vacancies to the structure
                vac_applied = _apply_vacancy_labels(surface, vac_labels)
                if mirror_both:
                    vac_applied = apply_vacancy_pattern_to_top_surface(vac_applied, tol=LAYER_TOLERANCE, verbose=False)
                
                # re-identify the surface and layers
                s2 = identify_surface_atoms(vac_applied, SURFACE_THRESHOLD) if IDENTIFY_SURFACE else vac_applied
                l2 = identify_atomic_layers(s2, LAYER_TOLERANCE) if IDENTIFY_LAYERS else s2
                
                # generate the adsorption sites
                if GENERATE_ADSORPTION_SITES:
                    ads = generate_adsorption_sites(l2, l2, nn_base)
                else:
                    ads = {
                        'cell_a': l2['cell_a'], 'cell_b': l2['cell_b'], 'cell_c': l2['cell_c'],
                        'cell_alpha': l2['cell_alpha'], 'cell_beta': l2['cell_beta'], 'cell_gamma': l2['cell_gamma'],
                        'atoms': l2['atoms'], 'layer_info': l2.get('layer_info', {}), 'adsorption_sites': {'top': [], 'hollow': [], 'bridge': []},
                        'nn_distance': 0.0, 'surface_layer': 1, 'vacancy_positions': l2.get('vacancy_positions', [])
                    }
                
                # duplicate statistics of the adatom combinations
                for k_ad in range(0, max(0, int(max_adatom_count)) + 1):
                    if (ENFORCE_EQUAL_ADATOM_AND_VACANCY and (k_ad != k_vac)) or \
                       (ASYMMETRIC_ONLY and (k_ad == k_vac)):
                        # following the constraint, combinations outside the target only get statistics and are skipped
                        key = (k_vac, k_ad)
                        ps = pair_stats.get(key, {'attempted': 0, 'saved': 0, 'skipped': 0})
                        pair_stats[key] = ps
                        continue
                    if k_ad == 0:
                        ad_combos = [tuple()]
                    else:
                        # prepare the sites in a deterministic order
                        all_sites = []
                        for t in ['top', 'hollow', 'bridge']:
                            sites_t = ads['adsorption_sites'].get(t, [])
                            sites_t_sorted = sorted(
                                sites_t,
                                key=lambda s: (_round_frac(s['x'], dedup_digits), _round_frac(s['y'], dedup_digits), s['z'])
                            )
                            all_sites.extend([(t, s) for s in sites_t_sorted])
                        
                        # generate the adatom combinations (with the distance constraint)
                        results = []
                        nn = ads['nn_distance']
                        threshold = max(0.0, float(min_distance_factor)) * nn
                        
                        def ok_with_current(sel, candidate):
                            st, site = candidate
                            for _, s2site in sel:
                                # distance computation taking the periodic boundary conditions into account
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
                    
                    # compute the duplicate-removal statistics (using the surface graph signature globally)
                    seen_signatures = set()
                    skipped_count = 0
                    saved_count = 0
                    
                    for ad_idx, ad_sel in enumerate(ad_combos, start=1):
                        # build the structure data
                        filtered = _build_filtered_adsorption_data(ads, ad_sel)
                        if mirror_both and ad_sel:
                            mirrored = mirror_selected_adatom_sites(ad_sel, l2)
                            for st, site in mirrored:
                                filtered['adsorption_sites'][st].append(site)
                        
                        # duplicate decision (graph_sig alone)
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
                        
                        # output the graph signature (if the setting is enabled)
                        if PRINT_GRAPH_SIGNATURES:
                            print_graph_signature(graph_sig, k_vac, k_ad, vac_idx, ad_idx, verbose=True, adatom_sites=ad_sel)
                        
                        # save the graph signature to a file (if the setting is enabled)
                        if SAVE_GRAPH_SIGNATURES_TO_FILE:
                            save_graph_signature_to_file(graph_sig, k_vac, k_ad, vac_idx, ad_idx, root_dir, base_stem, adatom_sites=ad_sel)
                        
                        if sig in seen_signatures:
                            skipped_count += 1
                            # for debugging: also output the signatures of skipped structures
                            if PRINT_GRAPH_SIGNATURES:
                                print_graph_signature(graph_sig, k_vac, k_ad, vac_idx, ad_idx, verbose=True, saved_path="[SKIPPED]", adatom_sites=ad_sel)
                        else:
                            seen_signatures.add(sig)
                            saved_count += 1
                    
                    # update the aggregation by count
                    key = (k_vac, k_ad)
                    ps = pair_stats.get(key, {'attempted': 0, 'saved': 0, 'skipped': 0})
                    ps['attempted'] += (saved_count + skipped_count)
                    ps['saved'] += saved_count
                    ps['skipped'] += skipped_count
                    pair_stats[key] = ps

                    # accumulate the statistics
                    total_saved += saved_count
                    total_skipped += skipped_count
                    
                    if verbose and PRINT_DUP_STATS_PER_COMBO and (saved_count > 0 or skipped_count > 0):
                        if skipped_count > 0:
                            print(f"  Duplicate statistics: {k_ad} adatoms - {saved_count} saved, {skipped_count} skipped (duplicate rate: {skipped_count/(saved_count+skipped_count)*100:.1f}%)")
                        else:
                            print(f"  Duplicate statistics: {k_ad} adatoms - {saved_count} saved, no duplicates")
        
        # output the overall duplicate-removal statistics (only once at the end)
        if verbose:
            print("\n" + "-"*60)
            print("Candidate structures and skip statistics by count")
            print("-"*60)
            for kv, ka in sorted(pair_stats.keys()):
                st = pair_stats[(kv, ka)]
                attempted = st['attempted']
                saved = st['saved']
                skipped = st['skipped']
                rate = (skipped / attempted * 100.0) if attempted > 0 else 0.0
                print(f"k_vac={kv}, k_ad={ka}: candidates {attempted}, saved {saved}, skipped {skipped}, skip rate {rate:.1f}%")

            print("\n" + "="*60)
            print("Overall duplicate-removal statistics")
            print("="*60)
            print(f"Total number of saved structures: {total_saved} structures")
            print(f"Total number of skipped structures: {total_skipped} structures")
            if total_saved + total_skipped > 0:
                print(f"Overall duplicate rate: {total_skipped/(total_saved+total_skipped)*100:.1f}%")
            print("="*60)
        
        # save the duplicate-removal statistics to a txt file
        save_duplication_stats_to_file(pair_stats, total_saved, total_skipped, statistics_dir, base_stem, max_vac_count, max_adatom_count)
        
        print("Duplicate-removal statistics finished. No structure files are created.")
        return
    
    # 0) prepare the output directory hierarchy
    base_stem = Path(output_cif).stem
    # new hierarchy: simpler folder names
    candidates_root = Path(OUTPUT_DIR) / base_stem
    raw_structures_dir = candidates_root / "structure"
    statistics_dir = candidates_root / "stats"
    summary_dir = candidates_root / "summary"
    
    # create the basic directory structure
    os.makedirs(candidates_root, exist_ok=True)
    os.makedirs(raw_structures_dir, exist_ok=True)
    os.makedirs(statistics_dir, exist_ok=True)
    os.makedirs(summary_dir, exist_ok=True)
    
    # directories for structures
    root_dir = raw_structures_dir / f"vac{int(max_vac_count)}_ad{int(max_adatom_count)}"
    os.makedirs(root_dir, exist_ok=True)
    
    if verbose:
        print(f"Candidate structure output root: {candidates_root}")
        print(f"  - raw structures: {raw_structures_dir}")
        print(f"  - statistics: {statistics_dir}")
        print(f"  - summary: {summary_dir}")
    # 1) identify the surface (vacancies may already be reflected in base_struct)
    surface = identify_surface_atoms_by_side(base_struct_after_trim, 'top', SURFACE_THRESHOLD) if IDENTIFY_SURFACE else base_struct_after_trim
    labels, label_coords = _list_surface_atom_labels_and_coords(surface)

    # utility: sample vacancy combinations (0..max_vac_count)
    import itertools

    def sample_vacancy_combinations(k):
        all_labels_sorted = sorted(labels)
        if k == 0:
            return [tuple()]
        combos = list(itertools.combinations(all_labels_sorted, k))
        total = len(combos)
        if total > enum_max_vac:
            if verbose:
                print(f"  Note: the combinations for k={k} vacancies reached the limit {enum_max_vac} and were truncated (total {total} -> {enum_max_vac})")
            combos = combos[:enum_max_vac]
        return combos

    # 2) scan k_vac and k_ad sequentially
    for k_vac in range(0, max(0, int(max_vac_count)) + 1):
        vac_dir = root_dir / f"vac_{k_vac}"
        os.makedirs(vac_dir, exist_ok=True)
        vac_combos = sample_vacancy_combinations(k_vac)
        if verbose:
            print(f"Enumeration: vacancy count k={k_vac}, {len(vac_combos)} candidate combinations")

        for vac_idx, vac_labels in enumerate(vac_combos, start=1):
            # apply the vacancies to the structure
            vac_applied = _apply_vacancy_labels(surface, vac_labels)
            # vacancy mirror (to the top end)
            if mirror_both:
                vac_applied = apply_vacancy_pattern_to_top_surface(vac_applied, tol=LAYER_TOLERANCE, verbose=False)

            # re-identify the surface and layers
            s2 = identify_surface_atoms_by_side(vac_applied, 'top', SURFACE_THRESHOLD) if IDENTIFY_SURFACE else vac_applied
            l2 = identify_atomic_layers(s2, LAYER_TOLERANCE) if IDENTIFY_LAYERS else s2

            # generate the nearest-neighbour distance and adsorption sites
            if GENERATE_ADSORPTION_SITES:
                ads = generate_adsorption_sites(l2, l2, nn_base)
            else:
                ads = {
                    'cell_a': l2['cell_a'], 'cell_b': l2['cell_b'], 'cell_c': l2['cell_c'],
                    'cell_alpha': l2['cell_alpha'], 'cell_beta': l2['cell_beta'], 'cell_gamma': l2['cell_gamma'],
                    'atoms': l2['atoms'], 'layer_info': l2.get('layer_info', {}), 'adsorption_sites': {'top': [], 'hollow': [], 'bridge': []},
                    'nn_distance': 0.0, 'surface_layer': 1, 'vacancy_positions': l2.get('vacancy_positions', [])
                }

            # enumerate the adatom combinations (0..max_adatom_count)
            # prepare the sites in a deterministic order (type priority: top > bridge > hollow, then x,y)
            type_order = {t: i for i, t in enumerate(['top', 'bridge', 'hollow'])}
            all_sites = []
            for t in ['top', 'bridge', 'hollow']:
                sites_t = ads['adsorption_sites'].get(t, [])
                # stable sort by the rounded x,y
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
                        # distance computation taking the periodic boundary conditions into account
                        d = calculate_periodic_distance(site['x'], site['y'], s2site['x'], s2site['y'], ads['cell_a'], ads['cell_b'], ads['cell_gamma'])
                        if d < threshold:
                            return False
                        # added: exact-coordinate-match check for sites merged as duplicates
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
                    print(f"    Note: the combinations for k_ad={k_ad} adatoms reached the limit {enum_max_ads} and were truncated")
                return results

            for k_ad in range(0, max(0, int(max_adatom_count)) + 1):
                if (ENFORCE_EQUAL_ADATOM_AND_VACANCY and (k_ad != k_vac)) or \
                   (ASYMMETRIC_ONLY and (k_ad == k_vac)):
                    # following the constraint, output generation is skipped for combinations outside the target
                    continue
                ad_dir = vac_dir / f"adatom_{k_ad}"
                cif_dir = ad_dir / 'cif'
                annot_dir = ad_dir / 'annotation'
                os.makedirs(cif_dir, exist_ok=True)
                os.makedirs(annot_dir, exist_ok=True)
                ad_combos = sample_adatom_combinations(k_ad)
                if verbose:
                    print(f"  Enumeration: adatom count k={k_ad}, {len(ad_combos)} candidate combinations")

                seen_signatures = set()
                skipped_count = 0
                saved_count = 0
                for ad_idx, ad_sel in enumerate(ad_combos, start=1):
                    # build adsorption_data for the CIF output
                    filtered = _build_filtered_adsorption_data(ads, ad_sel)
                    # also synthesize the top mirror
                    if mirror_both and ad_sel:
                        mirrored = mirror_selected_adatom_sites(ad_sel, l2)
                        for st, site in mirrored:
                            filtered['adsorption_sites'][st].append(site)

                    # near-duplicate removal (graph_sig alone)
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
                    
                    # save the graph signature to a file (if the setting is enabled)
                    if SAVE_GRAPH_SIGNATURES_TO_FILE:
                        graph_sig_dir = statistics_dir / "graph"
                        os.makedirs(graph_sig_dir, exist_ok=True)
                        save_graph_signature_to_file(graph_sig, k_vac, k_ad, vac_idx, ad_idx, graph_sig_dir, base_stem, adatom_sites=ad_sel)
                    
                    if sig in seen_signatures:
                        skipped_count += 1
                        # for debugging: also output the signatures of skipped structures
                        if PRINT_GRAPH_SIGNATURES:
                            print_graph_signature(graph_sig, k_vac, k_ad, vac_idx, ad_idx, verbose=True, saved_path="[SKIPPED]", adatom_sites=ad_sel)
                        continue
                    seen_signatures.add(sig)
                    saved_count += 1

                    # apply the vacuum layer (one-sided thickness) just before the end, then write out
                    if VACUUM_LAYER:
                        l2_centered, filtered_centered = recenter_structure_and_adsorption(l2, filtered, VACUUM_THICKNESS)
                    else:
                        l2_centered, filtered_centered = l2, filtered

                    # write out (simple naming)
                    suffix = f"_v{int(k_vac)}-{vac_idx:02d}_a{int(k_ad)}-{ad_idx:02d}"
                    file_name = f"{base_stem}{suffix}_{ads_element}.cif"
                    ads_cif_path = cif_dir / file_name
                    write_cif_with_adsorbate(str(ads_cif_path), l2_centered, filtered_centered, ads_element)
                    # output the graph signature (if the setting is enabled): also show the save path
                    if PRINT_GRAPH_SIGNATURES:
                        print_graph_signature(graph_sig, k_vac, k_ad, vac_idx, ad_idx, verbose=True, saved_path=str(ads_cif_path), adatom_sites=ad_sel)
                    if verbose:
                        print(f"  Saved: {ads_cif_path}")

                    # also write the structure annotation TXT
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
                            print(f"  Annotation: {annot_path}")
                    except Exception as _e:
                        print(f"  Failed to write the annotation: {_e}")
                
                # output the duplicate-removal statistics
                if verbose and PRINT_DUP_STATS_PER_COMBO:
                    if skipped_count > 0:
                        print(f"  Duplicate removal: {saved_count} saved, {skipped_count} skipped (duplicate rate: {skipped_count/(saved_count+skipped_count)*100:.1f}%)")
                    else:
                        print(f"  Duplicate removal: {saved_count} saved, no duplicates")
                
                # add to the overall statistics
                total_saved += saved_count
                total_skipped += skipped_count

                # update the aggregation by count
                key = (k_vac, k_ad)
                ps = pair_stats.get(key, {'attempted': 0, 'saved': 0, 'skipped': 0})
                ps['attempted'] += (saved_count + skipped_count)
                ps['saved'] += saved_count
                ps['skipped'] += skipped_count
                pair_stats[key] = ps
    
    # output the overall duplicate-removal statistics
    if verbose:
        print("\n" + "-"*60)
        print("Candidate structures and skip statistics by count")
        print("-"*60)
        for kv, ka in sorted(pair_stats.keys()):
            st = pair_stats[(kv, ka)]
            attempted = st['attempted']
            saved = st['saved']
            skipped = st['skipped']
            rate = (skipped / attempted * 100.0) if attempted > 0 else 0.0
            print(f"k_vac={kv}, k_ad={ka}: candidates {attempted}, saved {saved}, skipped {skipped}, skip rate {rate:.1f}%")

        print("\n" + "="*60)
        print("Overall duplicate-removal statistics")
        print("="*60)
        print(f"Total number of saved structures: {total_saved} structures")
        print(f"Total number of skipped structures: {total_skipped} structures")
        if total_saved + total_skipped > 0:
            print(f"Overall duplicate rate: {total_skipped/(total_saved+total_skipped)*100:.1f}%")
        print("="*60)
    
    # save the duplicate-removal statistics to a txt file
        save_duplication_stats_to_file(pair_stats, total_saved, total_skipped, statistics_dir, base_stem, max_vac_count, max_adatom_count)


_CIF_NAME_RE = re.compile(r"_v(\d+)-(\d+)_a(\d+)-(\d+)_")


def write_enumeration_ledger_csv(output_cif, facet, mode):
    """Write out the list of generated CIFs as an enumeration ledger CSV.

    Columns: filename, facet, mode, n_vac, n_ad, n_atoms
    Output: OUTPUT_DIR/<base_stem>_enumeration_ledger.csv

    Change made when porting (ledger output of the enumeration stage).
    The file name depends on the naming rule of enumerate_surface_states():
    "{base_stem}_v{k_vac}-{vac_idx:02d}_a{k_ad}-{ad_idx:02d}_{ads_element}.cif".
    """
    base_stem = Path(output_cif).stem
    candidates_root = Path(OUTPUT_DIR) / base_stem
    raw_structures_dir = candidates_root / "structure"

    rows = []
    for cif_path in sorted(raw_structures_dir.glob("**/cif/*.cif")):
        m = _CIF_NAME_RE.search(cif_path.name)
        if not m:
            debug_print(f"Enumeration ledger CSV: skipped because the file name does not match the pattern: {cif_path.name}")
            continue
        n_vac, _vac_idx, n_ad, _ad_idx = (int(x) for x in m.groups())
        try:
            struct = Structure.from_file(str(cif_path))
            n_atoms = len(struct)
        except Exception as e:
            print(f"Enumeration ledger CSV: failed to read {cif_path}: {e}")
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
    print(f"Saved the enumeration ledger CSV: {csv_path} ({len(rows)} rows)")
    return csv_path


def main():
    # Ported version: CLI arguments go through argparse (--config/--facet/--mode).
    # The rest of the processing assumes that inject_config() has already overwritten the module globals such as
    # INPUT_CIF_FILE/SUPERCELL_SIZE/OUTPUT_DIR/
    # ENFORCE_EQUAL_ADATOM_AND_VACANCY/ASYMMETRIC_ONLY (the old sys.argv branch was abolished).
    args = parse_args()
    inject_config(args)

    input_cif = INPUT_CIF_FILE
    nx, ny, nz = SUPERCELL_SIZE
    if OUTPUT_CIF_FILE is None:
        output_cif = generate_output_filename(input_cif, nx, ny, nz)
    else:
        output_cif = OUTPUT_CIF_FILE
    print(f"Config injection finished: facet={args.facet}, mode={args.mode}")

    # check that the input file exists
    if not os.path.exists(input_cif):
        print(f"Error: input file '{input_cif}' not found.")
        sys.exit(1)
    
    # create the output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Output directory: {OUTPUT_DIR}")
    
    # show the information of the directory dedicated to candidate structures
    base_stem = Path(output_cif).stem
    candidates_root = Path(OUTPUT_DIR) / base_stem
    print(f"Candidate structure directory: {candidates_root}")
    print("  - structure/: candidate structures")
    print("  - stats/: statistics")
    print("  - summary/: summaries and annotations")
    
    print(f"Input file: {input_cif}")
    print(f"Supercell size: {nx} x {ny} x {nz}")
    if VACUUM_LAYER:
        print(f"Vacuum layer: {VACUUM_THICKNESS} A (both ends)")
    if IDENTIFY_SURFACE:
        print(f"Surface atom identification: threshold {SURFACE_THRESHOLD} (fractional)")
    if IDENTIFY_LAYERS:
        print(f"Atomic layer identification: tolerance {LAYER_TOLERANCE}")
    if GENERATE_ADSORPTION_SITES:
        print("Adsorption site generation: enabled")
        print(f"  Adsorbate atom: {ADSORBATE_ELEMENT}")
        print(f"  Number of adatoms: {ADATOM_COUNT}")
    if ENUMERATE_SURFACE_STATES:
        print("Exhaustive generation: enabled")
        print(f"  Structure creation: {'enabled' if ENUM_CREATE_STRUCTURES else 'disabled'}")
        print(f"  Statistics display: {'enabled' if ENUM_SHOW_STATISTICS else 'disabled'}")
        print(f"  Vacancy limit: {ENUM_MAX_VACANCY_COMB_PER_K} per type")
        print(f"  Adatom limit: {ENUM_MAX_ADATOM_COMB_PER_K} per type")
        print(f"  Graph signature output: {'enabled' if PRINT_GRAPH_SIGNATURES else 'disabled'}")
        print(f"  Graph signature file saving: {'enabled' if SAVE_GRAPH_SIGNATURES_TO_FILE else 'disabled'}")
    print(f"Site summary TXT output: {'enabled' if OUTPUT_SITE_SUMMARY_TXT else 'disabled'}")
    if CREATE_SURFACE_VACANCIES:
        print("Surface vacancy generation: enabled")
        print(f"  Mode: {VACANCY_MODE}")
        if VACANCY_MODE == 'enumeration':
            print(f"  Exhaustive generation: 0..{VACANCY_COUNT} vacancies generated")
        else:
            print(f"  Fraction: {VACANCY_FRACTION}")
            print(f"  Count: {VACANCY_COUNT}")
            if VACANCY_MODE == 'labels':
                print(f"  Labels: {VACANCY_LABELS}")
    print(f"Output file: {output_cif}")
    
    try:
        # read the CIF file
        print("Reading the CIF file...")
        cif_data = read_cif_file(input_cif)
        print(f"Original structure: {len(cif_data['atoms'])} atoms")
        print(f"Original cell size: a={cif_data['cell_a']:.3f}, b={cif_data['cell_b']:.3f}, c={cif_data['cell_c']:.3f} A")
        # automatic setting of the adsorbate atom (default)
        if str(globals().get('ADSORBATE_ELEMENT', 'auto')).lower() in ['auto', '']:
            try:
                type_counts = {}
                for atom in cif_data['atoms']:
                    t = atom.get('type', '').strip() or 'X'
                    type_counts[t] = type_counts.get(t, 0) + 1
                # adopt the most frequent element
                inferred = max(type_counts.items(), key=lambda kv: kv[1])[0] if type_counts else 'X'
                globals()['ADSORBATE_ELEMENT'] = inferred
                print(f"Adsorbate atom: {inferred} (set automatically from the input CIF)")
            except Exception as e:
                print(f"Failed to set the adsorbate atom automatically: {e}")
        
        # create the supercell
        print("Creating the supercell...")
        supercell_data = create_supercell(cif_data, nx, ny, nz)
        print(f"Supercell: {len(supercell_data['atoms'])} atoms")
        print(f"Supercell size: a={supercell_data['cell_a']:.3f}, b={supercell_data['cell_b']:.3f}, c={supercell_data['cell_c']:.3f} A")
        
        # set the initial structure (the vacuum layer is adjusted later)
        final_data = supercell_data
        
        # identify the surface atoms
        if IDENTIFY_SURFACE:
            print("Identifying the surface atoms...")
            surface_data = identify_surface_atoms(final_data, SURFACE_THRESHOLD)
            print(f"Surface atoms: {len(surface_data['surface_atoms'])} atoms")
            print(f"Bulk atoms: {len(surface_data['bulk_atoms'])} atoms")
            print(f"Surface Z coordinate range: {surface_data['surface_z_range'][0]:.3f} - {surface_data['surface_z_range'][1]:.3f}")
            # output the coordinates of the vacancy candidates (surface atoms)
            print_surface_vacancy_candidates(surface_data)
            final_data = surface_data
        
        # identify the atomic layers
        if IDENTIFY_LAYERS:
            print("Identifying the atomic layers...")
            layer_data = identify_atomic_layers(final_data, LAYER_TOLERANCE)
            print(f"Number of pattern-based layers: {layer_data['total_layers']}")
            print("Information of each layer:")
            for layer_num, layer_info in layer_data['layer_info'].items():
                print(f"  Layer {layer_num}: Z coordinate {layer_info['z_coordinate']:.6f}, {layer_info['atom_count']} atoms")
            print(f"Number of unique Z coordinates: {len(layer_data['unique_z_values'])}")

            # remove top layers until they match the XY pattern of the bottom layer (layer 1)
            print("Removing top layers to match the layer pattern of the bottom surface...")
            trimmed = trim_top_layers_to_match_bottom(layer_data, LAYER_TOLERANCE, verbose=True)
            if trimmed.get('layers_removed', 0) > 0:
                print(f"Top layer removal finished: {trimmed['layers_removed']} layers removed")
            else:
                print("Removal of top layers was not needed (already matching)")

            # after the removal, re-identify the surface and layers (the vacuum layer is not adjusted yet at this stage)
            re_surface = identify_surface_atoms(trimmed, SURFACE_THRESHOLD) if IDENTIFY_SURFACE else trimmed
            re_layers = identify_atomic_layers(re_surface, LAYER_TOLERANCE) if IDENTIFY_LAYERS else re_surface
            final_data = re_layers

        # even when layer identification is not done, the vacuum layer is not adjusted at this stage
        
        # create the surface vacancies (if needed) -> re-run surface and layer identification after creation
        if CREATE_SURFACE_VACANCIES and VACANCY_MODE != "enumeration":
            print("Creating the surface vacancies...")
            vac_data = create_surface_vacancies(
                final_data,
                mode=VACANCY_MODE,
                count=VACANCY_COUNT,
                labels=VACANCY_LABELS
            )
            print(f"Number of atoms after vacancy creation: {len(vac_data['atoms'])} atoms")

            # re-identify the surface
            if IDENTIFY_SURFACE:
                print("Re-identifying the surface atoms after vacancy creation...")
                vac_surface = identify_surface_atoms(vac_data, SURFACE_THRESHOLD)
                print(f"Surface atoms: {len(vac_surface['surface_atoms'])} atoms")
                print(f"Bulk atoms: {len(vac_surface['bulk_atoms'])} atoms")
                print(f"Surface Z coordinate range: {vac_surface['surface_z_range'][0]:.3f} - {vac_surface['surface_z_range'][1]:.3f}")
                vac_data = vac_surface

            # re-identify the layers
            if IDENTIFY_LAYERS:
                print("Re-identifying the atomic layers after vacancy creation...")
                vac_layer = identify_atomic_layers(vac_data, LAYER_TOLERANCE)
                print(f"Number of pattern-based layers: {vac_layer['total_layers']}")
                print("Information of each layer:")
                for layer_num, layer_info in vac_layer['layer_info'].items():
                    print(f"  Layer {layer_num}: Z coordinate {layer_info['z_coordinate']:.6f}, {layer_info['atom_count']} atoms")
                print(f"Number of unique Z coordinates: {len(vac_layer['unique_z_values'])}")
                vac_data = vac_layer

            final_data = vac_data
        elif CREATE_SURFACE_VACANCIES and VACANCY_MODE == "enumeration":
            print("enumeration mode: vacancies are created later by exhaustive generation")
        
        # compute the nearest-neighbour distance (for the final structure)
        if GENERATE_ADSORPTION_SITES:
            print("Computing the nearest-neighbour distance (for the final structure)...")
            # verbose=False to avoid redundant output
            nn_distance = calculate_nearest_neighbor_distance(final_data, verbose=False)
        
        # generate the adsorption sites
        if GENERATE_ADSORPTION_SITES and IDENTIFY_LAYERS:
            print("Generating the adsorption sites...")
            adsorption_data = generate_adsorption_sites(final_data, final_data, nn_distance)
            print(f"Nearest-neighbour distance: {adsorption_data['nn_distance']:.3f} A")
            print(f"Surface layer: layer {adsorption_data['surface_layer']}")
            print("Number of adsorption sites:")
            for site_type, sites in adsorption_data['adsorption_sites'].items():
                print(f"  {site_type}: {len(sites)} sites")
            final_data = adsorption_data

            # --- if exhaustive generation is enabled, generate and save everything here ---
            if ENUMERATE_SURFACE_STATES:
                print("Exhaustive generation mode: outputting the combinations of vacancies/adsorption")
                # if needed, write the summary TXT first (no selected adatoms)
                if OUTPUT_SITE_SUMMARY_TXT:
                    # the TXT is saved in the summary directory of the new hierarchy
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
                # change made when porting: write the enumeration ledger CSV of the generated CIFs
                # (docs/design/13_stage1_enumerate_stage2_dedup.md Stage1 e.)
                write_enumeration_ledger_csv(output_cif, args.facet, args.mode)
                # skip the normal single-structure output (or continue)
                print("Exhaustive generation finished.")
                return

            # --- select adatom sites (when ADATOM_COUNT > 0, deterministic) ---
            selected_adatom_sites = []
            if ADATOM_COUNT > 0:
                print(f"adatom selection: target {ADATOM_COUNT}, minimum distance factor {ADATOM_MIN_DISTANCE_FACTOR} (deterministic)")
                selected_adatom_sites = select_adatom_sites_deterministic(
                    adsorption_data,
                    desired_count=ADATOM_COUNT,
                    min_factor=ADATOM_MIN_DISTANCE_FACTOR,
                )
                print(f"adatom selection: actually selected {len(selected_adatom_sites)} atoms")

            # --- align both ends to the same surface state (vacancies/adatoms) ---
            if MIRROR_SURFACE_STATE_BOTH_SIDES:
                # 1) apply the vacancy pattern to the top surface
                mirrored_vac = apply_vacancy_pattern_to_top_surface(final_data, tol=LAYER_TOLERANCE, verbose=True)
                # re-identify the surface and layers
                mirrored_surface = identify_surface_atoms(mirrored_vac, SURFACE_THRESHOLD) if IDENTIFY_SURFACE else mirrored_vac
                mirrored_layers = identify_atomic_layers(mirrored_surface, LAYER_TOLERANCE) if IDENTIFY_LAYERS else mirrored_surface
                final_data = mirrored_layers
            
            # save the coordinate information of the adsorption sites as a txt file
            if OUTPUT_SITE_SUMMARY_TXT:
                # the TXT is saved in the summary directory of the new hierarchy
                base_path = Path(output_cif)
                candidates_root = Path(OUTPUT_DIR) / f"{base_path.stem}_candidates"
                summary_dir = candidates_root / "summary"
                os.makedirs(summary_dir, exist_ok=True)
                txt_filename = str(summary_dir / (base_path.stem + '_adsorption_sites.txt'))
                # compute the mirrored adatoms (if needed)
                mirrored_selected_sites = []
                if MIRROR_SURFACE_STATE_BOTH_SIDES and selected_adatom_sites:
                    mirrored_selected_sites = mirror_selected_adatom_sites(selected_adatom_sites, final_data)
                # summary data reflecting the latest atom array/vacancies
                # the summary is written with coordinates after the final vacuum layer is applied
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
                print(f"Saved the adsorption site coordinate information: {txt_filename}")
            
            # generate a CIF in which atoms specified by the user are placed at the adsorption sites
            ads_el = ADSORBATE_ELEMENT
            ads_cif_filename = generate_adsorbate_filename(output_cif, ads_el)
            if selected_adatom_sites:
                # make a thin copy of adsorption_data and keep only the selected sites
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
                # also add the top mirror part
                if MIRROR_SURFACE_STATE_BOTH_SIDES:
                    mirrored_sites = mirror_selected_adatom_sites(selected_adatom_sites, final_data)
                    for stype, site in mirrored_sites:
                        filtered['adsorption_sites'][stype].append(site)
                # apply the vacuum layer just before the end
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
            print(f"Saved the CIF with the adsorbate atom ({ads_el}) placed: {ads_cif_filename}")
            
            # also write the annotation TXT of the final structure in non-enumeration mode
            try:
                # the annotation TXT is saved in the summary directory of the new hierarchy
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
                print(f"Saved the structure annotation TXT: {annot_path}")
            except Exception as _e:
                print(f"Failed to save the structure annotation TXT: {_e}")
        
        # save the output file (the main CIF is also saved after the final vacuum layer is applied)
        print("Saving the structure...")
        if VACUUM_LAYER:
            final_centered_only, _ = recenter_structure_and_adsorption(final_data, None, VACUUM_THICKNESS)
        else:
            final_centered_only = final_data
        write_cif_file(output_cif, final_centered_only, cif_data['content'])
        
        print(f"Structure created successfully: {output_cif}")
        
    except Exception as e:
        print(f"An error occurred: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
