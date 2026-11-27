# mattergen/

Modified MatterGen source code (Microsoft Corporation, MIT License) as it was used to fine-tune and sample the two models of the manuscript.
Provenance, file selection, renames, translation and equivalence checks are described in [`../NOTICE`](../NOTICE) (sections 1-4).

| Directory | Model | Content |
|---|---|---|
| `model1/` | Model 1 = fragment-cell model | training-time code of the fine-tuning and generation of Model 1 (internal commit `80ff7cf` plus the recorded working-tree difference) |
| `model2/` | Model 2 = bulk-fixed model | training-time code of the fine-tuning and generation of Model 2 (internal commit `bfd80a4`) |

Each directory holds the upstream `LICENSE` and `NOTICE`, the upstream README as `UPSTREAM_README.md`, the upstream `pyproject.toml`, and the package `mattergen/`
with only the files that the paper's pipeline reaches (Python files by import closure, the configuration files that Hydra reads for the training configuration, and the sampling configuration of Model 1).
Console scripts used by the pipeline: `mattergen-finetune` (both models), `mattergen-generate` (Model 1), `csv-to-dataset` (Model 2). Model 2 samples through `mattergen.generator.CrystalGenerator`
(see `scripts/pipeline_model2/20261001_bulkfix-v3-reflect/gen_v3.py`).

Install: `pip install -e mattergen/model1` or `pip install -e mattergen/model2` (one tree per environment, since both define the package `mattergen`). **Not tested.**
Note that the upstream `pyproject.toml` names `README.md` as the readme file, which is stored here as `UPSTREAM_README.md`, and that its console-script table contains entries for modules that are not included.
The pip freeze of the environment that was used is in `../environment/requirements-mattergen.txt`; the tests of the equivalence with the training-time code were run by putting the tree at the front of `PYTHONPATH` (NOTICE section 4).

The checkpoints are not in this repository (`../MANIFEST.tsv`, ids M1-5 and M2-5); the configuration stored in each checkpoint and the Hydra records are in `../data/model1/finetune/` and `../data/model2/finetune/`.
