# mattergen-surface (preview)

Preview of the data and scripts accompanying the manuscript
**"Energy-conditioned generation of Pt surface structures with a general-purpose crystal diffusion model"**
(manuscript prepared for the Japanese Journal of Applied Physics).

> **Status: preview. Not published; contents may change.**
> The permanent, citable deposit will be on Zenodo (DOI not yet issued: `10.5281/zenodo.XXXXXXX`).
> This repository holds the skeleton and the small data; the large items (checkpoints, generated and relaxed
> structure sets, DFT input/output sets) are listed in [`MANIFEST.tsv`](MANIFEST.tsv) and are planned for Zenodo.

## The two models

- **Model 1 (fragment-cell model; fragment-EPA conditioned, 3x3).** MatterGen fine-tuned on Pt(111), (100) and (110) 3x3 seven-layer slabs with vacancies and adatoms
  (349 structures; no reconstruction examples). The condition is the surface-fragment energy per atom (fragment EPA), evaluated with the MLIP
  MACE-MH-1 on the 16-20 surface-side atoms of each relaxed slab. The condition is supplied through adapter layers and classifier-free guidance is used at generation.
  A 63-atom slab is assembled from the generated surface-side region by slab completion.
- **Model 2 (bulk-fixed model; gamma-conditioned, Pt(110) 2x4).** MatterGen fine-tuned so that the lower four layers are fixed and only the coordinates of the surface-side atoms are diffused
  (coordinate-only reflected diffusion). The condition is the MLIP-relaxed surface energy gamma. The training set is 1,014 structures obtained by symmetry reduction of the enumeration of
  0-3 vacancies and 0-3 adatoms.

Definitions, thresholds and numbers are those of the manuscript's Methods; this README makes no claims beyond them.

## Model settings and code versions

Training and generation settings of the two models, and the versions of the code and models they depend on. The values are those recorded in the model specification cards
(`scripts/pipeline_model1/docs/model-specs/`, `scripts/pipeline_model2/model-spec/`) and in the ledgers (`ledgers/numbers.yaml`).

### Training and generation settings

| Item | Bulk-fixed model | Fragment-cell model (fragment-EPA-conditioned) |
|---|---|---|
| Starting point | mattergen_base, all parameters fine-tuned | mattergen_base, all parameters fine-tuned |
| Training epochs | 750 epochs | 750 epochs |
| Training seed | 42; replicate models 43 and 44 | not specified for the production model; the replicate models used +seed=1001 and +seed=1002 |
| Learning rate and optimizer | 1×10⁻⁴ (AdamW, cosine decay to 1×10⁻⁷) | 1×10⁻⁴ (AdamW, cosine decay to 1×10⁻⁷), unconditional probability 0.2 |
| Batch | 16 structures per step with gradient accumulation over 4 steps (effective batch size 64) | gradient accumulation over 8 steps (effective batch size 64) |
| Unconditional training steps | 20% (γ) | see the row above |
| Guidance strength at generation | 2.0 for the conditioned arms and 0.0 for the unconditional arm | 2.0 (conditioned) and 0 (unconditional) |
| Checkpoint used | the checkpoint with the lowest validation loss (epoch 664, validation loss 1.92), specified before the generated structures were examined | epoch 699 of 750 epochs (validation loss 0.25) |

Training and generation settings of the two models (the bulk-fixed model, conditioned on the surface energy γ, and the fragment-cell model, conditioned on the surface-fragment energy per atom, fragment EPA), as recorded in the model specification cards. mattergen_base is the pretrained MatterGen model (a crystal diffusion model pretrained on bulk crystals) from which both models were fine-tuned.

### Code versions and checksums

| Item | Value |
|---|---|
| MatterGen code for bulk-fixed model, commit | bfd80a4079b5048b1d64a9510c337fd3c2c6d6bb |
| MatterGen code for fragment-cell model, commit (with a recorded patch applied) | 80ff7cf0e7f05dbe47b0a16c7e703c4b1c641af9 |
| Patch applied for fragment-cell model, sha256 | e55fccd4b5af972d0a905a5a565968cb00d89ba0be27d917f7ab1b66188e3e8b (the patch itself is not included in this repository; see `NOTICE` section 1) |
| MACE-MH-1 model (head omat_pbe), sha256 | ec00a2705854622fbbd898ccfb7701072fcd674709102d009fb919c1b8cc5dde |

Source code of MatterGen (a crystal diffusion model pretrained on bulk crystals) used for training and generation of the bulk-fixed model (conditioned on the surface energy γ) and the fragment-cell model (conditioned on the surface-fragment energy per atom), and the MACE-MH-1 model (the machine-learned interatomic potential used for relaxation and energy evaluation; head omat_pbe is the dataset-specific output branch of this multi-head model selected here). Commit is the git revision of the code, and sha256 is the SHA-256 checksum of the patch or model file. Both code versions are included in this repository (`mattergen/model1/` and `mattergen/model2/`; see `NOTICE` section 1); the MACE sha256 is the value recorded in the configuration of the fragment-cell model replication.

## Layout

| Path | Content |
|---|---|
| `README.md` | this file |
| `LICENSE` | MIT (code, including the modified MatterGen code). Copyright lines: Microsoft Corporation (upstream) and 2026 nmdl-mizo (modifications) |
| `NOTICE` | origin of the modified MatterGen code (commits, patch checksum, file selection), the renames, the English translation, the equivalence checks, and the verbatim upstream LICENSE and NOTICE |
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
| `docs/` | `json_key_map.tsv`: the English key of every Japanese key of the json data files (the Japanese keys are written as `\uXXXX` escapes); see `NOTICE` section 3 |
| `mattergen/model1/` | training-time MatterGen code of Model 1 (fragment-cell model); correspondence to the internal commits is in `NOTICE` section 1 |
| `mattergen/model2/` | training-time MatterGen code of Model 2 (bulk-fixed model); correspondence to the internal commit is in `NOTICE` section 1 |
| `mattergen/README.md` | what the two trees contain and how to install them |
| `environment/` | environment records: `environment-mace-mh.yml` (conda env used for the MLIP and the figure scripts), `environment-mattergen-env.yml` and `requirements-mattergen.txt` (MatterGen side) |

### Notes on `data/`

- `data/model1/training/dataset.csv`: the `cut_cif` column holds paths relative to this repository (`data/model1/training/cut/<name>.cif`).
  Only the three structures needed for Fig. 1 are present there; all 349 cut structures are listed in `MANIFEST.tsv` (id M1-2).
- `data/model2/dft/per_structure_table/r4_dft50_si_table.{csv,md}`: per-structure table of the DFT-evaluated structures that were chosen without looking at gamma
  (formerly a table of the supplementary data). Columns of the CSV and their headings: `struct_id` = Structure; `arm` = Arm; `k` = Target level k; `converged` = DFT converged;
  `dgamma_mlip` = MLIP delta-gamma (+.3f); `delta_gamma_dft` = delta-gamma_DFT (+.3f, J m^-2); `hit_mlip` = In window (MLIP); `hit_dft_aligned` = In window (DFT, reference-aligned).
  Windows: the MLIP window is |gamma - t_k| <= N97 with gamma the MLIP-relaxed value; the reference-aligned DFT window is |delta-gamma_DFT - delta_k| <= N97 with delta_k = t_k - gamma_clean^MLIP (N40).
  The unconditional arm (U) appears twice, once for each of the L3 and L4 targets, so the row count exceeds the structure count.
  The values of N97 and N40 are given in `ledgers/numbers.yaml`.
- `data/model1/finetune/mattergen_state.json` records the commit, the list of changed files and the sha256 of the working-tree difference of the MatterGen checkout at training time. The patch itself is not distributed; `NOTICE` section 1 gives its sha256 and file list and says which of the files are in `mattergen/model1/`.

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
Identifiers of the MatterGen configuration that contained the first author's surname (the names of the number-of-atoms distributions, of the data module and of the experiment-tracking project) were renamed in the code, in the recorded files and in the scripts alike (`NOTICE` section 2); the checkpoints do not contain them.

## About the scripts

- `scripts/` is a record of what was run on the authors' computing cluster. It contains site-specific details (paths, partition names, host names, module names) and does not run unchanged elsewhere.
  `${PROJECT_ROOT}` and `${MATTERGEN_MODEL2}` (the root of the internal working tree of Model 2; its training-time code is `mattergen/model2/`) are read through `PATHMAP.tsv`.
- The model specification cards (`scripts/pipeline_model1/docs/model-specs/pt3facet-epasurf.yaml`, `scripts/pipeline_model2/model-spec/bulkfix-v3-pt110.yaml`) carry a `content_sha256` of the Markdown file of the card.
  It is the value of the original, Japanese file; the translated Markdown files hash differently.
- The numbers of files and bytes in `MANIFEST.tsv` for `mattergen/model1/`, `mattergen/model2/` and `environment/` (ids MG-1, MG-2, TP-4) were measured on the files of this repository after the translation.

## Environment records

`environment/` holds exports taken on 2026-11-27: `environment-mace-mh.yml` (`conda env export --no-builds`; the environment of the figure scripts and the MLIP calculations),
and for the MatterGen side a two-layer construction, a virtual environment built on the conda environment `mattergen-env` (Python 3.10): `environment-mattergen-env.yml` for the conda layer and `requirements-mattergen.txt` for the packages of the virtual environment
(the line of MatterGen itself is replaced by a comment; install it from `mattergen/model1` or `mattergen/model2`). These are the environments as they were on 2026-11-27; they are not guaranteed to be identical to the environments of the training (2026-08 and 2026-10) and generation runs.

## Licence

- Code (`scripts/`): MIT, see `LICENSE`.
- Data (`data/`): CC BY 4.0, see `data/LICENSE`.
- MatterGen-derived code (`mattergen/`): MIT, with the copyright lines in `LICENSE` and the upstream notices in `NOTICE` and in each tree.
