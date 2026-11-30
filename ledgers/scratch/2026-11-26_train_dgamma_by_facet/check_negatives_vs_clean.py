"""Match the 3 structures with negative Δγ against the relaxed clean slab of the same facet with StructureMatcher (auxiliary check. Reads only the post-relaxation CIFs of Stage3)."""
from pathlib import Path
from ase.io import read
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.analysis.structure_matcher import StructureMatcher
R = Path("${PROJECT_ROOT}/pt-surface-model-for-paper/03_relax/output/converged")
pairs = [("Pt_100_3x3x1_v2-01_a2-151_Pt", "Pt_100_3x3x1_v0-01_a0-01_Pt"),
         ("Pt_110_3x3x1_v2-01_a0-01_Pt", "Pt_110_3x3x1_v0-01_a0-01_Pt"),
         ("Pt_110_3x3x1_v0-01_a2-319_Pt", "Pt_110_3x3x1_v0-01_a0-01_Pt")]
for stol in (0.3, 0.5):
    sm = StructureMatcher(ltol=0.2, stol=stol, angle_tol=5, primitive_cell=False, scale=False)
    for a, b in pairs:
        sa = AseAtomsAdaptor.get_structure(read(str(R / f"{a}_relaxed.cif")))
        sb = AseAtomsAdaptor.get_structure(read(str(R / f"{b}_relaxed.cif")))
        rms = sm.get_rms_dist(sa, sb)
        print(f"stol={stol} {a} (n={len(sa)}) vs {b} (n={len(sb)}): fit={sm.fit(sa, sb)} rms={rms}")
