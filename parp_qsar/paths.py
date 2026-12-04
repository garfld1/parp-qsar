"""Repository paths and column names shared by the QSAR pipeline."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"

BINDINGDB_WORKBOOK = DATA_DIR / "Binding Affinities (Ki) Dataset.xlsx"
CHEMBL_CSV = DATA_DIR / "CHEMBL3105_Ki_data.csv"
COCONUT_CSV = DATA_DIR / "coconut.csv"
DESCRIPTOR_WORKBOOK = DATA_DIR / "Binding_Affinity_w_Descriptors.xlsx"
CLEAN_CSV = OUTPUT_DIR / "clean_descriptor_data.csv"
RESULTS_CSV = OUTPUT_DIR / "model_results.csv"
RANKING_CSV = OUTPUT_DIR / "ranking_results.csv"
RFE_STEP_CSV = OUTPUT_DIR / "rfe_step_comparison.csv"
ENRICHMENT_CSV = OUTPUT_DIR / "enrichment_results.csv"
ENRICHMENT_PLOT = OUTPUT_DIR / "enrichment.png"
SCAFFOLD_FOLDS_CSV = OUTPUT_DIR / "scaffold_folds.csv"
SCAFFOLD_RFE_CSV = OUTPUT_DIR / "scaffold_rfe_steps.csv"
SCAFFOLD_RESULTS_CSV = OUTPUT_DIR / "scaffold_model_results.csv"
SCAFFOLD_RANKING_CSV = OUTPUT_DIR / "scaffold_ranking_results.csv"
SCAFFOLD_ENRICHMENT_PLOT = OUTPUT_DIR / "scaffold_enrichment.png"
MORGAN_RF_JOBLIB = OUTPUT_DIR / "morgan_random_forest.joblib"
COCONUT_TOP_CSV = OUTPUT_DIR / "coconut_top1.csv"
REFERENCE_INHIBITORS_CSV = DATA_DIR / "parp_reference_inhibitors.csv"
DOCKING_LIBRARY_CSV = OUTPUT_DIR / "docking" / "parp1_library.csv"
DOCKING_OUTDIR = OUTPUT_DIR / "docking" / "parp1"
LASSO_FEATURES_CSV = OUTPUT_DIR / "lasso_features.csv"
SHAP_SUMMARY_CSV = OUTPUT_DIR / "shap_summary.csv"
PREDICTION_PLOT = OUTPUT_DIR / "rf_predictions.png"
SHAP_PLOT = OUTPUT_DIR / "shap_summary.png"
TSNE_PLOT = OUTPUT_DIR / "tsne.png"

SMILES_COL = "Ligand SMILES"
TARGET_COL = "Ki (nM)"
RANDOM_STATE = 42

# Dropped before modeling in the descriptor notebooks.
DROP_COLUMNS = ("3D Mol", "ABC", "ABCGG")


def ensure_output_dir() -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR
