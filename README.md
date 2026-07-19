# Using ML to Predict Activity of PARP Inhibitors

## Rationale

Traditional drug discovery is costly and time-intensive, making early identification of promising compounds critical. This project develops an interpretable QSAR framework to predict the binding affinity (Ki) of PARP1 inhibitors from molecular descriptors, enabling rapid virtual screening while identifying the chemical properties most strongly associated with inhibitor potency.

## Methods

A dataset of 2,109 PARP1 inhibitors was collected from BindingDB and ChEMBL, standardized, deduplicated, and processed to generate 1,826 molecular descriptors using RDKit, OpenBabel, and Mordred. After descriptor cleanup, feature selection methods (LASSO, RFE, and PCA) were compared before training Random Forest, Linear Regression, and Neural Network models. Model performance was evaluated using 5-fold cross-validation, while SHAP analysis was used to interpret the molecular descriptors driving binding affinity predictions.

## Results

The final dataset contained 1,209 unique compounds and 1,314 curated molecular descriptors. LASSO feature selection combined with a Random Forest regressor achieved the best overall performance (R² = 0.85), while SHAP identified key electronic, connectivity, and topological descriptors governing PARP1 binding affinity. The resulting QSAR pipeline provides an interpretable framework for prioritizing candidate compounds and guiding structure-based optimization in early-stage drug discovery.
