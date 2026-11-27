"""n53: summary for simulated review #14. For the 50 DFT-computed structures: (a) the selection rule, (b) retention from MLIP-in-window to DFT-in-window, (c) displacement of the 2 L4 outliers before and after relaxation.
Standard library only (numpy is not available in /usr/bin/python3 of the overseer machine). Run: /usr/bin/python3 -I n53_dft_window_retention.py
The inputs are read only. The output is n53_dft_window_retention.json in the same directory.
"""
import csv, json, math, os, sys

R = '${PROJECT_ROOT}/fcc-surface/runs/'
ROB = R + '20261026_bulkfix-v3-robustness/'
P_DFT_TABLE = ROB + 'dft/results/dft_table.csv'
P_SELECTION = ROB + 'dft/results/selection_list.json'
P_EVAL_S43 = ROB + 'gen_s43/results/eval_samples.csv'
P_TARGETS = R + '20261002_bulkfix-v3-eval/results/targets.json'
P_CALC = ROB + 'dft/calc/'
P_D_SELECT = ROB + 'dft/scripts/d_select.py'
P_NUMBERS = '${PROJECT_ROOT}/fcc-surface/paper/jjap-pt-surface/numbers.yaml'
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'n53_dft_window_retention.json')

HALF = 0.10            # numbers.yaml N15 / g99_gate.py:37 HIT_A. The judgment is |γ−t| <= HALF
ARMS = ['L1', 'L2', 'L3', 'L4', 'U']
OUTLIERS = ['s43_L4_1', 's43_L4_4']
NUMBERS_N14_ROUNDED = {'L1': 2.0854, 'L2': 2.3047, 'L3': 2.5517, 'L4': 2.7987}   # numbers.yaml N14 text (4 decimals)


def read_csv(p):
    with open(p, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


# ---------- inputs ----------
tg = json.load(open(P_TARGETS))
T = {'L1': tg['t_1'], 'L2': tg['t_2'], 'L3': tg['t_3'], 'L4': tg['t_4']}
sel = json.load(open(P_SELECTION))
dft = [r for r in read_csv(P_DFT_TABLE) if r['role'] == 'sample']
ev = read_csv(P_EVAL_S43)
ev_by = {(r['arm'], int(r['i'])): r for r in ev}
assert len(dft) == 50 and all(r['converged'] == 'True' for r in dft)
assert [x['struct_id'] for x in sel['items']] == [r['struct_id'] for r in dft]

# ---------- check of the target gamma (numbers.yaml N14/N15 and the target column of eval_samples) ----------
target_check = {}
for a in ['L1', 'L2', 'L3', 'L4']:
    ev_t = {float(r['target']) for r in ev if r['arm'] == a}
    target_check[a] = dict(targets_json=T[a], rounded4=round(T[a], 4), numbers_yaml_N14=NUMBERS_N14_ROUNDED[a],
                           match_rounded4=(round(T[a], 4) == NUMBERS_N14_ROUNDED[a]),
                           eval_samples_target_unique=sorted(ev_t), eval_samples_target_equals_targets_json=(ev_t == {T[a]}),
                           window_lo=T[a] - HALF, window_hi=T[a] + HALF)
target_check['U'] = dict(targets_json=None, note='U is unconditional generation and has no target of its own arm (the target column of eval_samples is empty). The window is counted separately for each of the targets L1 to L4')
target_check['half_width'] = dict(value=HALF, numbers_yaml_N15=0.10, match=(HALF == 0.10),
                                  rule='|gamma - target| <= 0.10 (same as g99_gate.py:124)')

# ---------- per-row summary ----------
rows = []
for r in dft:
    a, i = r['arm'], int(r['i'])
    e = ev_by[(a, i)]
    gm, gd = float(r['gamma_mace_post']), float(r['gamma_dft_abs'])
    # does the MLIP gamma of dft_table agree with gamma_post of eval_samples (only rounding differences are allowed)
    assert abs(gm - float(e['gamma_post'])) < 1e-6, (r['struct_id'], gm, e['gamma_post'])
    tg_list = ['L1', 'L2', 'L3', 'L4'] if a == 'U' else [a]
    win = {}
    for t in tg_list:
        win[t] = dict(mlip_in=abs(gm - T[t]) <= HALF, dft_in=abs(gd - T[t]) <= HALF,
                      mlip_dev=gm - T[t], dft_dev=gd - T[t])
    rows.append(dict(struct_id=r['struct_id'], arm=a, i=i, N=int(r['N']), gamma_mlip=gm, gamma_dft=gd,
                     delta=gd - gm, abs_delta=abs(gd - gm), windows=win,
                     mlip_max_disp_relax=float(e['max_disp_relax']), match_split=e['match_split']))

# ---------- (b) retention per level ----------
b = {}
for a in ARMS:
    sub = [x for x in rows if x['arm'] == a]
    tgs = ['L1', 'L2', 'L3', 'L4'] if a == 'U' else [a]
    d = {}
    for t in tgs:
        m_in = [x for x in sub if x['windows'][t]['mlip_in']]
        both = [x for x in m_in if x['windows'][t]['dft_in']]
        d[t] = dict(n_dft=len(sub), n_mlip_in=len(m_in), n_mlip_in_and_dft_in=len(both),
                    n_dft_in_total=sum(1 for x in sub if x['windows'][t]['dft_in']),
                    n_dft_in_but_mlip_out=sum(1 for x in sub if x['windows'][t]['dft_in'] and not x['windows'][t]['mlip_in']),
                    mlip_in_ids=[x['struct_id'] for x in m_in],
                    retained_ids=[x['struct_id'] for x in both],
                    dropped=[dict(struct_id=x['struct_id'], gamma_mlip=x['gamma_mlip'], gamma_dft=x['gamma_dft'],
                                  window=[T[t] - HALF, T[t] + HALF]) for x in m_in if not x['windows'][t]['dft_in']],
                    # presence of near-boundary cases (|dev-0.10|<0.01): check of cases whose judgment could move by rounding or at the boundary
                    near_boundary=[dict(struct_id=x['struct_id'], mlip_dev=x['windows'][t]['mlip_dev'], dft_dev=x['windows'][t]['dft_dev'])
                                   for x in sub if min(abs(abs(x['windows'][t]['mlip_dev']) - HALF), abs(abs(x['windows'][t]['dft_dev']) - HALF)) < 0.01])
    b[a] = d

# ---------- (a) selection rule and population ----------
pool = {}
for a in ARMS:
    pr = [r for r in ev if r['arm'] == a]
    g = [float(r['gamma_post']) for r in pr]
    tgs = ['L1', 'L2', 'L3', 'L4'] if a == 'U' else [a]
    pool[a] = dict(n=len(pr), n_broken_post=sum(r['broken_post'] == 'True' for r in pr),
                   mlip_in_window_full_pool={t: sum(1 for v in g if abs(v - T[t]) <= HALF) for t in tgs},
                   mlip_in_window_first10={t: sum(1 for v in g[:10] if abs(v - T[t]) <= HALF) for t in tgs})
# basis for the selection not reading the gamma column (the READ_COLS line of d_select.py is saved verbatim)
with open(P_D_SELECT, encoding='utf-8') as f:
    dsel = f.read().splitlines()
sel_src = {k: dsel[k - 1] for k in (5, 22, 67, 68)}
a_part = dict(selection_list=P_SELECTION, tag=sel['tag'], n=sel['n'], columns_read=sel['columns_read'],
              L_common_i=sel['L_common_i'], U_i=sel['U_i'], eval_samples_source=sel['source'],
              per_arm_counts={a: sum(1 for it in sel['items'] if it['arm'] == a) for a in ARMS},
              rule_text_d_select_py_L5=sel_src[5], READ_COLS_L22=sel_src[22], l_idx_L67=sel_src[67], u_idx_L68=sel_src[68],
              pool=pool, n_dft_rows=len(dft), n_converged=sum(r['converged'] == 'True' for r in dft))


# ---------- (c) displacement before and after the DFT relaxation (POSCAR -> CONTCAR, minimum image) ----------
def read_vasp(p):
    L = open(p).read().splitlines()
    scale = float(L[1].split()[0])
    lat = [[float(x) * scale for x in L[k].split()[:3]] for k in (2, 3, 4)]
    n = int(L[6].split()[0])
    k = 7
    sd = L[k].strip().lower().startswith('s')
    if sd: k += 1
    assert L[k].strip().lower().startswith('d'), p
    k += 1
    fr, fl = [], []
    for j in range(n):
        t = L[k + j].split()
        fr.append([float(t[0]), float(t[1]), float(t[2])])
        fl.append(t[3:6] if sd else None)
    return lat, fr, fl


def displacement(sid):
    lat0, f0, fl0 = read_vasp(P_CALC + sid + '/POSCAR')
    lat1, f1, fl1 = read_vasp(P_CALC + sid + '/CONTCAR')
    assert all(abs(lat0[a][b] - lat1[a][b]) < 1e-9 for a in range(3) for b in range(3))
    ds = []
    for u, v in zip(f0, f1):
        df = [(v[c] - u[c]) - round(v[c] - u[c]) for c in range(3)]
        ds.append([sum(df[a] * lat0[a][c] for a in range(3)) for c in range(3)])
    mag = [math.sqrt(sum(x * x for x in d)) for d in ds]
    free = [j for j, f in enumerate(fl0) if f is not None and 'T' in f]
    fixed_moved = max((mag[j] for j in range(len(mag)) if j not in free), default=0.0)
    jm = max(range(len(mag)), key=lambda j: mag[j])
    return dict(n_atoms=len(mag), n_free=len(free), n_fixed=len(mag) - len(free),
                max_disp_A=mag[jm], max_disp_atom_index0=jm, max_disp_atom_frac_z_before=f0[jm][2],
                max_disp_vector_A=ds[jm], rmsd_all_A=math.sqrt(sum(m * m for m in mag) / len(mag)),
                rmsd_free_A=math.sqrt(sum(mag[j] ** 2 for j in free) / len(free)),
                max_disp_fixed_atoms_A=fixed_moved)


def run_status(sid):
    d = P_CALC + sid + '/'
    out = open(d + 'OUTCAR', errors='replace').read()
    nion = out.count('free  energy   TOTEN')
    return dict(ionic_steps=nion, reached_required_accuracy=('reached required accuracy' in out))


disp = {}
for x in rows:
    disp[x['struct_id']] = dict(displacement(x['struct_id']), **run_status(x['struct_id']))

c = {}
for sid in OUTLIERS:
    x = next(r for r in rows if r['struct_id'] == sid)
    c[sid] = dict(struct_id=sid, gamma_mlip=x['gamma_mlip'], gamma_dft=x['gamma_dft'], delta_dft_minus_mlip=x['delta'],
                  abs_delta=x['abs_delta'], N=x['N'], mlip_max_disp_relax=x['mlip_max_disp_relax'], match_split=x['match_split'],
                  mlip_in_L4=x['windows']['L4']['mlip_in'], dft_in_L4=x['windows']['L4']['dft_in'],
                  poscar=P_CALC + sid + '/POSCAR', contcar=P_CALC + sid + '/CONTCAR', **disp[sid])
others = [v for k, v in disp.items() if k not in OUTLIERS]
c['others_48_summary'] = dict(
    max_disp_A_max=max(v['max_disp_A'] for v in others), max_disp_A_median=sorted(v['max_disp_A'] for v in others)[len(others) // 2],
    rmsd_free_A_max=max(v['rmsd_free_A'] for v in others),
    rmsd_free_A_median=sorted(v['rmsd_free_A'] for v in others)[len(others) // 2])
# top by |Δ| (check whether the 2 L4 points are the only large outliers among all 50)
top = sorted(rows, key=lambda x: -x['abs_delta'])[:5]
c['top5_abs_delta'] = [dict(struct_id=x['struct_id'], gamma_mlip=x['gamma_mlip'], gamma_dft=x['gamma_dft'], abs_delta=x['abs_delta']) for x in top]

res = dict(script=os.path.abspath(__file__), inputs=dict(dft_table=P_DFT_TABLE, selection=P_SELECTION, eval_samples=P_EVAL_S43,
           targets=P_TARGETS, calc_root=P_CALC),
           gamma_dft_definition='gamma_dft_abs = 1.8949 + delta_gamma_dft (GAMMA_OFFSET of d_aggregate.py. 1.8949 is the label_offset of the gamma of the MLIP clean surface. Δγ is a difference between DFT values)',
           target_check=target_check, a_selection=a_part, b_retention=b, c_outliers=c, per_structure=rows, per_structure_displacement=disp)
with open(OUT, 'w', encoding='utf-8') as f:
    json.dump(res, f, indent=1, ensure_ascii=False)
    f.write('\n')

# standard output (summary)
print('targets', {k: (v.get('targets_json'), v.get('match_rounded4')) for k, v in target_check.items() if k in ('L1', 'L2', 'L3', 'L4')})
for a in ARMS:
    for t, d in b[a].items():
        print(a, 'vs', t, 'n_dft', d['n_dft'], 'mlip_in', d['n_mlip_in'], 'both', d['n_mlip_in_and_dft_in'], 'dft_in_total', d['n_dft_in_total'], 'near_boundary', len(d['near_boundary']))
for sid in OUTLIERS:
    v = c[sid]
    print(sid, v['gamma_mlip'], v['gamma_dft'], v['abs_delta'], 'max', v['max_disp_A'], 'rmsd_all', v['rmsd_all_A'], 'rmsd_free', v['rmsd_free_A'], v['ionic_steps'], v['reached_required_accuracy'])
print('others', c['others_48_summary'])
print('wrote', OUT)
