# Using ML to Predict Activity of PARP Inhibitors

## Rationale

Traditional drug discovery is costly and time-intensive, making early identification of promising compounds critical. This project develops an interpretable QSAR framework to predict the binding affinity (Ki) of PARP1 inhibitors from molecular descriptors, enabling rapid virtual screening while identifying the chemical properties most strongly associated with inhibitor potency.

## Methods

A dataset of 2,109 PARP1 inhibitors was collected from BindingDB and ChEMBL, standardized, deduplicated, and processed to generate 1,826 molecular descriptors using RDKit, OpenBabel, and Mordred. After descriptor cleanup, feature selection methods (LASSO, RFE, and PCA) were compared before training Random Forest, Linear Regression, and Neural Network models. Model performance was evaluated using 5-fold cross-validation, while SHAP analysis was used to interpret the molecular descriptors driving binding affinity predictions.

## Results

The final dataset contained 1,209 unique compounds and 1,314 curated molecular descriptors. LASSO feature selection combined with a Random Forest regressor achieved the best overall performance (R² = 0.85), while SHAP identified key electronic, connectivity, and topological descriptors governing PARP1 binding affinity. The resulting QSAR pipeline provides an interpretable framework for prioritizing candidate compounds and guiding structure-based optimization in early-stage drug discovery.

## Layout

```
parp_qsar/
  prepare.py     # merge sources, clean descriptors
  features.py    # scale, PCA, LASSO, RFE, FBED, OMP
  models.py      # 5-fold RMSE, MAE, and R²
  explain.py     # SHAP and prediction plots
data/            # BindingDB, ChEMBL, and the descriptor workbook
outputs/         # cleaned table, metrics, and plots (not committed)
```

`data/Binding Affinities (Ki) Dataset.xlsx` and `data/CHEMBL3105_Ki_data.csv` are the activity sources. `data/Binding_Affinity_w_Descriptors.xlsx` is the Mordred descriptor table those notebooks were already using. `prepare` cleans that workbook. Pass `--recompute-descriptors` to rebuild 2D Mordred descriptors from the activity tables instead. 3D conformer generation is not rerun.

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python -m parp_qsar prepare
python -m parp_qsar train
python -m parp_qsar explain
```

`prepare` writes `outputs/clean_descriptor_data.csv`. `train` standardizes those descriptors, selects features with LASSO, and compares linear regression, random forest, and a neural network with 5-fold cross-validation. Results go to `outputs/model_results.csv`.

Optional training flags repeat the other notebook comparisons:

```bash
python -m parp_qsar train --pca --svr --omp --tsne
python -m parp_qsar train --rfe
python -m parp_qsar train --fbed
python -m parp_qsar train --shap
```

`--rfe` and `--fbed` search the full descriptor matrix and are much slower than the default LASSO run. `--shap` is the same step as `python -m parp_qsar explain`: fit the random forest on the LASSO features, write `outputs/shap_summary.csv`, and save the summary and prediction-versus-actual plots.
