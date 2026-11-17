# mattergen-surface (preview)

Preview of the data and scripts accompanying the manuscript
**"Energy-conditioned generation of Pt surface structures with a general-purpose crystal diffusion model"**
(manuscript prepared for the Japanese Journal of Applied Physics).

> **Status: preview. Not published; contents may change.**
> The permanent, citable deposit will be on Zenodo (DOI not yet issued: `10.5281/zenodo.XXXXXXX`).
> This repository holds the skeleton and the small data; the large items (checkpoints, generated and relaxed
> structure sets, DFT input/output sets) are listed in [`MANIFEST.tsv`](MANIFEST.tsv) and are planned for Zenodo.

## The two models

- **Model 1 (fragment-EPA conditioned, 3x3).** MatterGen fine-tuned on Pt(111), (100) and (110) 3x3 seven-layer slabs with vacancies and adatoms
  (349 structures; no reconstruction examples). The condition is the surface-fragment energy per atom (fragment EPA), evaluated with the MLIP
  MACE-MH-1 on the 16-20 surface-side atoms of each relaxed slab. The condition is supplied through adapter layers and classifier-free guidance is used at generation.
  A 63-atom slab is assembled from the generated surface-side region by slab completion.
- **Model 2 (bulk-fixed, gamma-conditioned, Pt(110) 2x4).** MatterGen fine-tuned so that the lower four layers are fixed and only the coordinates of the surface-side atoms are diffused
  (coordinate-only reflected diffusion). The condition is the MLIP-relaxed surface energy gamma. The training set is 1,014 structures obtained by symmetry reduction of the enumeration of
  0-3 vacancies and 0-3 adatoms.

Definitions, thresholds and numbers are those of the manuscript's Methods; this README makes no claims beyond them.

## Layout

| Path | Content |
|---|---|
| `README.md` | this file |
| `LICENSE` | MIT (code). Copyright holder: provisional, to be confirmed by the authors |
| `NOTICE` | MatterGen MIT notice (upstream LICENSE and NOTICE) and a note that MatterGen-derived code is planned for this repository |
| `THIRD_PARTY.md` | MatterGen base weights (source only), MACE-MH-1 (source and sha256), VASP 6.4.2 and POTCAR (not included) |
| `MANIFEST.tsv` | the large items that are not in this repository: location in the planned Zenodo record, number of files, bytes, sha256 (checkpoints), status |
| `PATHMAP.tsv` | how the original working-tree paths that appear in ledgers and scripts map to files in this repository (or to `MANIFEST.tsv` ids) |
| `data/` | small data, CC BY 4.0 (`data/LICENSE`) |
| `data/model1/` | `training/` (dataset table, group table, three example structures for Fig. 1), `finetune/` (configuration and provenance), `generation/`, `reconstruction/`, `evaluation/`, `summary/`, `dft/` (two final structures for Fig. 3 and the 1x3 and dipole-sensitivity tables), `seed_replicates/` |
| `data/model2/` | `training/` (train/val/test, constants, enumeration keys), `finetune/` (Hydra configuration), `eval_seed42/` (evaluation tables; four example relaxed structures for Fig. 1), `confirmation/`, `robustness/`, `dft/`, `reanalysis/` |
| `scripts/figures/` | the six figure scripts and `paperfig.py` (input paths rewritten to be relative to this repository) |
| `scripts/pipeline_model1/` | Model 1 pipeline configuration, runner, gates, per-stage scripts, model specification |
| `scripts/pipeline_model2/` | Model 2 scripts of the four runs (build, evaluation, robustness, confirmation) and model specification |
| `scripts/reanalysis/` | `audit/`: the audit re-analysis scripts; `numbers/`: scripts that recompute individual numbers of the manuscript, with their JSON outputs |
| `ledgers/` | snapshots of the manuscript's number, claim and figure ledgers (`numbers.yaml`, `claims.yaml`, `figures.yaml`; copy time and sha256 in `SNAPSHOT.txt`), poster-era aggregate JSON files, `dft_validation.csv` |
| `mattergen/README.md` | the modified MatterGen code will be added after its provenance is confirmed |

### Notes on `data/`

- `data/model1/training/dataset.csv`: the `cut_cif` column holds paths relative to this repository (`data/model1/training/cut/<name>.cif`).
  Only the three structures needed for Fig. 1 are present there; all 349 cut structures are listed in `MANIFEST.tsv` (id M1-2).
- `data/model2/dft/per_structure_table/r4_dft50_si_table.{csv,md}`: per-structure table of the DFT-evaluated structures that were chosen without looking at gamma
  (formerly Supplementary Table S4). Columns of the CSV and their headings: `struct_id` = Structure; `arm` = Arm; `k` = Target level k; `converged` = DFT converged;
  `dgamma_mlip` = MLIP delta-gamma (+.3f); `delta_gamma_dft` = delta-gamma_DFT (+.3f, J m^-2); `hit_mlip` = In window (MLIP); `hit_dft_aligned` = In window (DFT, reference-aligned).
  Windows: the MLIP window is |gamma - t_k| <= N97 with gamma the MLIP-relaxed value; the reference-aligned DFT window is |delta-gamma_DFT - delta_k| <= N97 with delta_k = t_k - gamma_clean^MLIP (N40).
  The unconditional arm (U) appears twice, once for each of the L3 and L4 targets, so the row count exceeds the structure count.
  The values of N97 and N40 are given in `ledgers/numbers.yaml`.
- `data/model1/finetune/mattergen_state.patch` is the recorded working-tree difference of the MatterGen checkout at training time; path and account strings were sanitized, so it is a record, not an applicable patch.

## Figures: script and input of each

All inputs are in this repository. Set `FIG_OUT_DIR` to choose where the PNG files are written (default `./fig_out`; never inside the repository tree).
The scripts need `matplotlib`, `numpy`, `pandas`, `ase` and (Fig. 6) `scipy`.

| Figure | Script (in `scripts/figures/`) | Input files (in `data/`) |
|---|---|---|
| Fig. 1 (`F0_model_overview`) | `fig_F0_model_overview.py` (+ `fig_F0_structs.py`) | `model1/training/dataset.csv`, `model1/training/cut/*`, `model1/training/relaxed_examples/*`, `model1/dft/relax_trackg/cand_epa_-4.8_gen_23/CONTCAR`, `model2/training/train.csv`, `model2/eval_seed42/results/eval_samples.csv`, `model2/eval_seed42/relax/L*/` |
| Fig. 2 (`F1_facet_selection`) | `fig_F1_facet_selection.py` | `model1/training/dataset.csv`, `model1/reconstruction/recon_summary.csv`, `model1/evaluation/post_relax_epa.csv` |
| Fig. 3 (`F2_pt110_stable_candidates`) | `fig_F2_pt110_stable_candidates.py` | `model1/summary/delta_gamma_dft_gen-epasurf-s42-20260808.json`, `model1/dft/relax_trackg/{clean_110,cand_epa_-4.8_gen_23}/CONTCAR` |
| Fig. 4 (`F3_gamma_pre_post`) | `fig_F3_gamma_pre_post.py` | `model2/training/{constants.json,train.csv,val.csv,test.csv}`, `model2/eval_seed42/results/{targets.json,eval_samples.csv}` |
| Fig. 5 (`F4_nontrain_extraction`) | `fig_F4_nontrain_extraction.py` | `model2/confirmation/v105_gate.json` |
| Fig. 6 (`F5_mlip_vs_dft`) | `fig_F5_mlip_vs_dft.py` | `model2/dft/robustness50/dft_table.csv`, `model2/robustness/g99_gate.json` |

## Checkpoints and checksums (not in this repository)

| Model | Public name (planned) | sha256 |
|---|---|---|
| Model 1 | `model1_epoch699.ckpt` | `36173db08d1246bf302548f7e575ddcd45f19a0e1ce8c82a52e09ff8f7572e05` |
| Model 2 | `model2_epoch664.ckpt` | `fc0a520a674fc257d43e81219ddc6f794ad99eded0ac4227676e2bef3256702a` |

MACE-MH-1 (not redistributed): sha256 `ec00a2705854622fbbd898ccfb7701072fcd674709102d009fb919c1b8cc5dde`.

## Third-party material

See [`THIRD_PARTY.md`](THIRD_PARTY.md). **No POTCAR file (and no OUTCAR or vasprun.xml) is included.**
The MatterGen base weights and MACE-MH-1 are not redistributed; where to obtain them and their checksums are given there.

## Paths in ledgers and scripts

Paths in the ledgers and scripts are those of the authors' working environment. They were replaced by placeholders
(`${PROJECT_ROOT}` for the project tree, `${VASP_INSTALL}` for the VASP installation, `${NFS_MOUNT_*}` for the three mount-point spellings of the lab file server, `${WANDB_CREDENTIALS_FILE}`, `${WANDB_HOST}`).
`PATHMAP.tsv` gives, for each file taken over, the original path (with `${PROJECT_ROOT}`) and the path in this repository. For the large items that are not in this repository, one row per original directory or file gives the `MANIFEST.tsv` id; paths below such a directory (for example the `src_cif` and `relaxed_cif` columns of `data/model1/evaluation/relax_generated_summary.csv`) are covered by that row.
The scripts under `scripts/pipeline_*`, `scripts/reanalysis` are provided as records of the procedure; they are not guaranteed to run unchanged outside the authors' environment.
Some identifiers that belong to the (not yet included) MatterGen configuration, such as the names of the number-of-atoms distributions and of the data module, contain the first author's surname; they are kept
as they are because they must match the MatterGen code that will be added; these occurrences are deliberate.

## Licence

- Code (`scripts/`): MIT, see `LICENSE`.
- Data (`data/`): CC BY 4.0, see `data/LICENSE`.
- MatterGen-derived material (to be added): MIT, with the upstream notices in `NOTICE`.
