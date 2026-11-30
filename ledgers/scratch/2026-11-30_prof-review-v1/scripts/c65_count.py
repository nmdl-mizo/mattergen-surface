#!/usr/bin/python3
"""C65 verification (pure python, no numpy): count vacancies in the outermost layer and adatoms above it for the most
stable generated Pt(110) structure (Fig. 3 black ring; DFT-relaxed CONTCAR of cand_epa_-4.8_gen_23) relative to the clean
3x3 Pt(110) slab (DFT-relaxed CONTCAR). Layers are separated by z (gap > GAP angstrom).
Usage: c65_count.py <out.log>"""
import sys

T = "${PROJECT_ROOT}/pt-surface-model-for-paper/11_dft/output/gen-epasurf-s42-20260808/relax_trackg"
CLEAN = f"{T}/clean_110/CONTCAR"
BEST = f"{T}/cand_epa_-4.8_gen_23/CONTCAR"
GAP = 0.45  # A: Pt(110) interlayer spacing ~1.39 A; in-layer z spread after relaxation is checked below


def read_poscar(p):
    L = open(p).read().split("\n")
    s = float(L[1])
    cell = [[float(x) * s for x in L[i].split()] for i in (2, 3, 4)]
    assert L[5].split() == ["Pt"], L[5]
    n = int(L[6].split()[0])
    i = 7
    if L[i].strip().lower().startswith("s"):
        i += 1
    assert L[i].strip().lower().startswith("d"), L[i]
    f = [[float(x) for x in L[i + 1 + k].split()[:3]] for k in range(n)]
    return cell, f


def zcart(cell, f):
    c = cell[2][2]
    z = [x[2] * c for x in f]
    if max(z) - min(z) > 0.6 * c:
        z = [v + c if v < 0.5 * c else v for v in z]
    return z


def layers_by_z(z, gap=GAP):
    o = sorted(range(len(z)), key=lambda i: -z[i])
    lab = [0] * len(z)
    k = 0
    for j in range(1, len(o)):
        if z[o[j - 1]] - z[o[j]] > gap:
            k += 1
        lab[o[j]] = k
    return lab


def mean(v):
    return sum(v) / len(v)


out = []
R = {}
for name, p in (("clean", CLEAN), ("best", BEST)):
    cell, f = read_poscar(p)
    z = zcart(cell, f)
    lab = layers_by_z(z)
    nl = max(lab) + 1
    out.append(f"== {name}: {p}")
    out.append(f"cell a,b,c = {cell[0][0]:.4f} {cell[1][1]:.4f} {cell[2][2]:.4f} A; atoms = {len(z)}; z-layers (gap>{GAP} A) = {nl}")
    zm = []
    for k in range(nl):
        zz = [z[i] for i in range(len(z)) if lab[i] == k]
        zm.append(mean(zz))
        out.append(f"  layer {k} (0=top): n={len(zz):2d}  z mean={mean(zz):8.3f}  spread(max-min)={max(zz) - min(zz):.3f} A")
    R[name] = dict(z=z, lab=lab, f=f, zmean=zm, n=[sum(1 for l in lab if l == k) for k in range(nl)])

cn, bn = R["clean"]["n"], R["best"]["n"]
out.append("")
out.append(f"clean layer populations (top->bottom): {cn}")
out.append(f"best  layer populations (top->bottom): {bn}")
assert cn == [9] * 7, cn
zc = R["clean"]["zmean"]
zb = R["best"]["z"]
deep = [zb[i] for i in range(63) if R["best"]["lab"][i] == max(R["best"]["lab"])]
shift = zc[-1] - mean(deep)   # deepest layers are fixed in the DFT relaxation; align to the clean z grid
spacing = mean([zc[k] - zc[k + 1] for k in range(6)])
out.append(f"deepest-layer shift (best -> clean frame) = {shift:+.4f} A; mean interlayer spacing of clean = {spacing:.3f} A")
zb_al = [v + shift for v in zb]
above = [i for i in range(63) if zb_al[i] > zc[0] + 0.5 * spacing]
inplane = [i for i in range(63) if zc[0] - 0.5 * spacing < zb_al[i] <= zc[0] + 0.5 * spacing]
below = [i for i in range(63) if zb_al[i] <= zc[0] - 0.5 * spacing]
vac = 9 - len(inplane)
out.append(f"best: atoms above the pristine outermost-layer plane (adatoms) = {len(above)}")
out.append(f"best: atoms in the pristine outermost-layer plane = {len(inplane)} (pristine: 9) -> vacancies in the outermost layer = {vac}")
out.append(f"best: atoms below = {len(below)} (pristine layers 2-7: 54)")
out.append(f"check: vacancies - adatoms = {vac - len(above)} (63 atoms in both slabs)")
# row structure: fractional coordinates along a ([001], 3 sites) and b ([1-10], 3 sites)
fb = R["best"]["f"]
def idx(i):
    return (round(fb[i][0] * 3) % 3, round(fb[i][1] * 3) % 3)
out.append(f"adatom sites (a-index, b-index): {[idx(i) for i in above]}")
out.append(f"outermost-layer sites (a-index, b-index): {[idx(i) for i in inplane]}")
fc = R["clean"]["f"]
top_c = [i for i in range(63) if R["clean"]["lab"][i] == 0]
out.append(f"clean outermost-layer sites (a-index, b-index): {[(round(fc[i][0]*3) % 3, round(fc[i][1]*3) % 3) for i in top_c]}")
out.append("fractional a (along [001]) of adatoms: " + str(sorted(round(fb[i][0], 3) for i in above)))
out.append("fractional b (along [1-10]) of adatoms: " + str(sorted(round(fb[i][1], 3) for i in above)))
out.append("fractional a of outermost-layer atoms: " + str(sorted(round(fb[i][0], 3) for i in inplane)))
out.append("fractional a of clean outermost-layer atoms: " + str(sorted(round(fc[i][0], 3) for i in top_c)))
ok = (vac, len(above)) == (3, 3)
out.append(f"RESULT: vacancies={vac} adatoms={len(above)} -> {'PASS (3 and 3)' if ok else 'FAIL (not 3 and 3)'}")
open(sys.argv[1], "w").write("\n".join(out) + "\n")
print("\n".join(out))
sys.exit(0 if ok else 2)
