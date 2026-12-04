# Using ML to Predict Activity of PARP Inhibitors

## Rationale

Traditional drug discovery is costly and time-intensive, making early identification of promising compounds critical. This project develops an interpretable QSAR framework to predict the binding affinity (Ki) of PARP1 inhibitors from molecular descriptors, then uses that model to rank a natural-product library and dock the shortlist into the PARP1 catalytic site alongside known inhibitors.

## Pipeline

```mermaid
flowchart TD
    sources["BindingDB and ChEMBL Ki"] --> prepare["prepare"]
    prepare --> train["train: Morgan and RFECV, 5-fold"]
    train --> explain["explain: SHAP"]

    sources --> fit["fit: Morgan random forest"]
    coconut["COCONUT"] --> screen["screen: top 1% by predicted pKi"]
    fit --> screen

    screen --> library["docking library"]
    refs["Olaparib, rucaparib, niraparib, talazoparib"] --> library
    crystal["PDB 7KK5 chain A"] --> receptor["prepare-receptor"]
    library --> dock["Vina and rDock"]
    receptor --> dock
    dock --> mmgbsa["MM/GBSA"]
    mmgbsa --> plip["PLIP interaction tables"]
```

## Methods

A dataset of 2,109 PARP1 inhibitors was collected from BindingDB and ChEMBL, standardized, deduplicated, and processed to generate 1,826 molecular descriptors using RDKit, OpenBabel, and Mordred. After descriptor cleanup, feature selection methods (LASSO, RFE, and PCA) were compared before training Random Forest, Linear Regression, and Neural Network models. Model performance was evaluated using 5-fold cross-validation, while SHAP analysis was used to interpret the molecular descriptors driving binding affinity predictions.

The comparison uses two feature sets and six regressors. Morgan fingerprints are radius-2, 2048-bit vectors (ECFP4) from the ligand SMILES, with constant bits dropped. Mordred descriptors are the cleaned table after a greedy |r| > 0.95 correlation filter and RFECV. RFECV step sizes 10, 25, 50, and 100 are compared, and the step with the best mean test R² is kept, with a larger step winning ties within 0.01 R². The models are a mean dummy, linear regression, random forest, XGBoost, a one-hidden-layer network, and an RBF support-vector regressor. The target is pKi = 9 − log10(Ki in nM). Each compound is scored by a 5-fold model that did not train on it, and every metric is computed once on that pooled list. Strong binders are pKi ≥ 9 (Ki ≤ 1 nM) and, separately, pKi ≥ 8 (Ki ≤ 10 nM). Ranking metrics are the enrichment factor at 1%, 5%, and 10%, ROC AUC, PR AUC, BEDROC with α = 20, and F1 at the pKi cutoff.

`train --scaffold` holds out whole Bemis–Murcko scaffolds. Each scaffold is the largest fragment of the ligand, and larger scaffolds are placed first so the five folds stay similar in size. A scaffold never sits on both sides of a fold. Inside each fold, Morgan bits that are constant on the training scaffolds are dropped, and the correlation filter and RFECV step search see only those training scaffolds. The inner RFECV split keeps training scaffolds intact. Metrics are still computed once on the pooled predictions.

`fit` trains a separate Morgan random forest on every compound in the activity table. Those fingerprints are the full radius-2, 2048-bit vectors, including bits that do not vary in the training table, so a new molecule is scored with the same generator. `screen` ranks `data/coconut.csv` by predicted pKi and writes the top 1%.

Docking uses auth chain A of PDB 7KK5 (`PARP1_7KK5.cif`). Chains B–D are additional copies of the catalytic domain and are dropped. The site is the co-crystal ligand 3JD (niraparib), the largest bound organic residue after waters, ions, cryoprotectants, and modified amino acids are excluded. Vina receives a 20 Å cubic box centered on that ligand. rDock receives a sphere cavity at the same center whose diameter equals that edge. Crystallographic waters whose oxygen lies inside the box are kept, given TIP3P hydrogens, and written into the Vina PDBQT, the rDock mol2, and the PLIP complex. The prepared receptor is already under `docking/receptors/parp1/`.

The docking table is one row per canonical SMILES from the COCONUT shortlist and four FDA-approved inhibitors (olaparib, rucaparib, niraparib, and talazoparib). A molecule present in both lists is kept once, with `set` equal to `both`. Experimental Ki for the references comes from the activity table. Each ligand is docked independently with Vina (exhaustiveness 16, up to 10 poses) and rDock (50 runs, then a 1 Å heavy-atom diversity filter, up to 10 poses). Retained poses are rescored with single-point MM/GBSA in OpenMM: GBn2 implicit solvent, ff14SB on the receptor, OpenFF Sage with NAGL AM1-BCC charges on the ligand. Heavy atoms stay at the docked coordinates, hydrogens are relaxed, and a more negative energy ranks first. PLIP writes interaction tables for the top pose and for the top 5 and top 10 poses, once at exact interaction type and once at residue contact.

## Results

The final dataset contained 1,209 unique compounds and 1,314 curated molecular descriptors. LASSO feature selection combined with a Random Forest regressor achieved the best overall performance (R² = 0.85), while SHAP identified key electronic, connectivity, and topological descriptors governing PARP1 binding affinity. The resulting QSAR pipeline provides an interpretable framework for prioritizing candidate compounds and guiding structure-based optimization in early-stage drug discovery.

On pKi, the random forest reached R² 0.71 with Morgan fingerprints (RMSE 0.51, MAE 0.34) and R² 0.70 with the RFECV descriptors (RMSE 0.52, MAE 0.37). For Ki ≤ 1 nM binders, Morgan enrichment was 11.2-fold at 1% screened and 7.3-fold at 5% (ROC AUC 0.90); the descriptor model was 11.2-fold and 7.7-fold (ROC AUC 0.90). RFECV kept step 100, which is 158 descriptors (mean test R² 0.70). A constant score has enrichment 1. RBF SVR on those descriptors reached R² 0.72, with the same 11.2-fold enrichment at 1% and 7.0-fold at 5%. The Morgan network did not fit (R² −4.1).

With whole scaffolds held out, and with the correlation filter and RFECV refit on each training fold, the random forest reached R² 0.67 on Morgan fingerprints (RMSE 0.54, MAE 0.38) and R² 0.65 on the selected descriptors (RMSE 0.56, MAE 0.41). Ki ≤ 1 nM enrichment was 8.0-fold at 1% and 7.3-fold at 5% for Morgan (ROC AUC 0.90), and 8.0-fold and 6.0-fold for the descriptors (ROC AUC 0.89). RFECV kept step 100 in every fold, retaining 158 to 565 descriptors.

## Layout

```
PARP1_7KK5.cif                         # PARP1 catalytic domain, PDB 7KK5
parp_qsar/
  prepare.py                           # merge sources, clean descriptors
  features.py                          # Morgan fingerprints, scale, PCA, LASSO, RFE, FBED, OMP
  models.py                            # cross-validation, fit, and library ranking
  explain.py                           # SHAP and prediction plots
  docking/
    prepare_receptors.py               # chain A, Vina box, rDock cavity, site waters
    library.py                         # COCONUT shortlist plus reference inhibitors
    dual_engine_docking.py             # Vina and rDock, then MM/GBSA
    mmgbsa.py                          # OpenMM single-point rescoring
    plip_tables.py                     # pose interaction tables
    run_dock.sh                        # prepare the receptor if needed, then dock
docking/
  structures/PARP1_7KK5_chainA.pdb
  receptors/parp1/                     # prepared Vina and rDock receptor
data/                                  # activities, descriptors, COCONUT, references
outputs/                               # metrics, model, shortlist, docking tables
```

`data/Binding Affinities (Ki) Dataset.xlsx` and `data/CHEMBL3105_Ki_data.csv` are the activity sources. `data/Binding_Affinity_w_Descriptors.xlsx` is the Mordred descriptor table those notebooks were already using. `prepare` cleans that workbook. Pass `--recompute-descriptors` to rebuild 2D Mordred descriptors from the activity tables instead. 3D conformer generation is not rerun. `data/coconut.csv` is the natural-product library (`identifier`, `smiles`). `data/parp_reference_inhibitors.csv` is written from the four reference inhibitors when it is missing.

## Setup

```bash
pip install -r requirements.txt
```

QSAR training uses the packages in `requirements.txt`. Docking also needs AutoDock Vina and an rDock install on the machine. They are not installed by pip. Point the commands at those binaries with `--vina` and `--rdock-root`, or set `VINA` and `RDOCK_ROOT` for `run_dock.sh`. Meeko (`mk_prepare_receptor.py`) has to be on `PATH` when the receptor is prepared. MM/GBSA uses the OpenMM, OpenFF, and NAGL packages already listed in `requirements.txt`.

## Run

```bash
python -m parp_qsar prepare
python -m parp_qsar train
python -m parp_qsar train --scaffold
python -m parp_qsar explain
```

`prepare` writes `outputs/clean_descriptor_data.csv`. `train` builds Morgan fingerprints, selects Mordred descriptors with a correlation filter and RFECV, and compares the dummy, linear regression, random forest, XGBoost, neural network, and RBF SVR on pKi. Regression metrics go to `outputs/model_results.csv`. Ranking metrics go to `outputs/ranking_results.csv`. The RFECV step comparison goes to `outputs/rfe_step_comparison.csv`, and the Morgan random-forest cumulative-gain curve for Ki ≤ 1 nM binders goes to `outputs/enrichment.png`.

`train --scaffold` repeats that comparison on the scaffold split and leaves the shuffled-split files in place. Fold membership goes to `outputs/scaffold_folds.csv`. The per-fold RFECV search goes to `outputs/scaffold_rfe_steps.csv`. Regression and ranking metrics go to `outputs/scaffold_model_results.csv` and `outputs/scaffold_ranking_results.csv`. The Morgan random-forest cumulative-gain curve goes to `outputs/scaffold_enrichment.png`.

Optional training flags repeat the other notebook comparisons:

```bash
python -m parp_qsar train --pca --svr --omp --tsne
python -m parp_qsar train --rfe
python -m parp_qsar train --fbed
python -m parp_qsar train --shap
```

`--rfe` and `--fbed` search the full descriptor matrix and are much slower than the default Morgan fingerprint run. `--shap` is the same step as `python -m parp_qsar explain`: fit the random forest on the LASSO features, write `outputs/shap_summary.csv`, and save the summary and prediction-versus-actual plots.

Screen the COCONUT library, then dock the shortlist with the reference inhibitors:

```bash
python -m parp_qsar fit
python -m parp_qsar screen
python -m parp_qsar prepare-receptor
python -m parp_qsar dock --preflight-only
python -m parp_qsar dock
```

`fit` writes `outputs/morgan_random_forest.joblib`. The printed R² is the training-set fit. `screen` ranks `data/coconut.csv` and writes the top 1% to `outputs/coconut_top1.csv` (`rank`, `identifier`, `smiles`, `predicted_pKi`, `predicted_Ki_nM`). `--fraction` changes the slice, and `--library` points at another CSV with a `smiles` column.

`prepare-receptor` keeps chain A, builds the 20 Å site around 3JD, and writes `docking/receptors/parp1/receptors.json` plus the Vina PDBQT and rDock prm, mol2, and cavity. `--drop-waters` leaves the site dry. `--skip-rdock` prepares the Vina receptor only. The checked-in receptor can be reused, so this step is only needed when the structure or box changes.

`dock` builds `outputs/docking/parp1_library.csv` from the shortlist and the reference inhibitors, then writes tables under `outputs/docking/parp1/`. Carried columns are `set`, `predicted_pKi`, and `Ki (nM)` when they are present. Each engine gets a top-1 table and frequency tables for the top 5 and top 10 poses, at interaction-type and residue resolution (`vina_PARP1_type_top1.csv`, `rdock_PARP1_residue_frequency_top10.csv`, and the same pattern for the other combinations). `docking_scores.csv` holds the engine scores and the MM/GBSA scores. `failures.csv`, `docking_coverage_summary.csv`, `docking_checkpoint.jsonl`, and `run_manifest.json` record the run. `--limit 2` is a short smoke test. `--resume` continues a checkpoint. `--skip-mmgbsa` ranks poses by the docking score. `--save-poses` writes retained poses under `poses/`.

`parp_qsar/docking/run_dock.sh` prepares the receptor when `receptors.json` is missing, then calls `dock`. Extra arguments are forwarded, including `--limit` and `--skip-mmgbsa`. A `--limit` run uses `outputs/docking/parp1_smoke` unless `OUTDIR` is set. `FORCE_PREP=1` rebuilds an existing receptor directory. `WORKERS`, `CPU_PER_JOB`, `EXHAUSTIVENESS`, `VINA`, `RDOCK_ROOT`, and `PY` override the script defaults.

Interaction tables can be rebuilt from a finished checkpoint without docking again:

```bash
python -m parp_qsar.docking.plip_tables --outdir outputs/docking/parp1
```
