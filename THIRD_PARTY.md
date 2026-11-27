# Third-party material

This repository does not redistribute any of the items below. Only how to obtain them and,
where available, a checksum is given.

## MatterGen (code and base weights)

- Upstream: MatterGen by Microsoft Corporation, MIT licence (https://github.com/microsoft/mattergen).
- The pretrained base checkpoint that was fine-tuned in this work (directory name `mattergen_base`) is **not** redistributed.
  Obtain it from the upstream distribution. The upstream model card states that the weights are released under the MIT licence
  and were trained on Materials Project and Alexandria data (both CC BY 4.0).
  File size of the copy used: 461,370,350 bytes. (sha256 not recorded in this preview.)
- Modified MatterGen source code: included in `mattergen/model1/` and `mattergen/model2/` (provenance in `NOTICE`, section 1; see `mattergen/README.md`).
  The upstream licence and notices are reproduced verbatim in `NOTICE` (section 5) and in each of the two trees.

## MACE-MH-1 (machine-learned interatomic potential)

- Used for all MLIP relaxations and single-point energies (head `omat_pbe`). Not redistributed.
- Distributor: the MACE foundation-model releases (https://github.com/ACEsuit/mace-foundations/releases/download/mace_mh_1/mace-mh-1.model;
  URL as listed in the `mace` Python package installed in the authors' environment).
- Model file used here: 59,208,715 bytes, sha256 `ec00a2705854622fbbd898ccfb7701072fcd674709102d009fb919c1b8cc5dde`.
- The licence terms of the distribution have not been checked by the authors at the time of writing (to be confirmed before release).

## VASP and POTCAR

- DFT calculations used VASP 6.4.2 (with VTST). VASP itself is commercial software and is not included.
- PAW potentials: PBE set, Pt (`TITEL = PAW_PBE Pt 04Feb2005`). **POTCAR files are not included and are not redistributed.**
  OUTCAR and vasprun.xml files are also left out, because they may carry POTCAR-derived header information.
- What is provided for DFT: in this preview, the two final structures (CONTCAR) used in Fig. 3 and the extracted energy tables (`data/*/dft/`).
  The full sets of INCAR, KPOINTS, POSCAR, CONTCAR and OSZICAR files are listed in `MANIFEST.tsv` and planned for the Zenodo record.
