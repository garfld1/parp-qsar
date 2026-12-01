"""Build the modeling table from BindingDB, ChEMBL, and Mordred descriptors."""

from pathlib import Path

import numpy as np
import pandas as pd

from parp_qsar.paths import (
    BINDINGDB_WORKBOOK,
    CHEMBL_CSV,
    CLEAN_CSV,
    DESCRIPTOR_WORKBOOK,
    DROP_COLUMNS,
    SMILES_COL,
    TARGET_COL,
    ensure_output_dir,
)

# Columns missing for more than a quarter of the original activity set were
# removed before modeling. A second pass drops anything still missing for
# 5% or more of the remaining rows.
SPARSE_FRACTION = 0.25
MISSING_FRACTION = 0.05


def canonicalize_smiles(value):
    """Return a canonical SMILES string, or None when RDKit cannot parse it."""
    if not isinstance(value, str) or not value.strip():
        return None
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    try:
        molecule = Chem.MolFromSmiles(value)
    except Exception:
        return None
    if molecule is None:
        return None
    return Chem.MolToSmiles(molecule, canonical=True)


def parse_ki(value):
    """Coerce a Ki value to float. Inequalities such as '>1000' keep the bound."""
    if isinstance(value, str):
        text = value.strip()
        if text.startswith(">"):
            text = text[1:].strip()
        value = text
    number = pd.to_numeric(value, errors="coerce")
    if pd.isna(number):
        return np.nan
    return float(number)


def load_activity_table() -> pd.DataFrame:
    """Merge BindingDB and ChEMBL Ki records and deduplicate canonical SMILES."""
    binding = pd.read_excel(
        BINDINGDB_WORKBOOK,
        usecols=[SMILES_COL, TARGET_COL],
    )
    chembl = pd.read_csv(CHEMBL_CSV, usecols=["canonical_smiles", "standard_value"])
    chembl = chembl.rename(
        columns={"canonical_smiles": SMILES_COL, "standard_value": TARGET_COL}
    )
    activity = pd.concat([binding, chembl], ignore_index=True)
    activity[SMILES_COL] = activity[SMILES_COL].map(canonicalize_smiles)
    activity[TARGET_COL] = activity[TARGET_COL].map(parse_ki)
    activity = activity.dropna(subset=[SMILES_COL, TARGET_COL])
    activity = activity.drop_duplicates(subset=[SMILES_COL]).reset_index(drop=True)
    return activity


def compute_2d_descriptors(smiles: pd.Series) -> pd.DataFrame:
    """Calculate 2D Mordred descriptors. 3D conformer generation is not rerun."""
    from mordred import Calculator, descriptors
    from rdkit import Chem

    calculator = Calculator(descriptors, ignore_3D=True)
    molecules = []
    for value in smiles:
        molecules.append(Chem.MolFromSmiles(value) if isinstance(value, str) else None)
    return calculator.pandas(molecules)


def load_descriptor_workbook(nrows: int | None = None) -> pd.DataFrame:
    if not DESCRIPTOR_WORKBOOK.exists():
        raise FileNotFoundError(
            f"Descriptor workbook not found at {DESCRIPTOR_WORKBOOK}. "
            "Re-run with --recompute-descriptors to build 2D descriptors "
            "from the BindingDB and ChEMBL tables."
        )
    return pd.read_excel(DESCRIPTOR_WORKBOOK, nrows=nrows)


def _descriptor_columns(frame: pd.DataFrame) -> list[str]:
    skip = {SMILES_COL, TARGET_COL, *DROP_COLUMNS}
    columns = []
    for column in frame.columns:
        name = str(column)
        if name in skip or name.startswith("Unnamed"):
            continue
        columns.append(column)
    return columns


def clean_descriptors(frame: pd.DataFrame) -> pd.DataFrame:
    """Coerce descriptors to numbers and drop sparse, empty, and constant columns."""
    cleaned = frame.copy()
    cleaned = cleaned.loc[:, ~cleaned.columns.duplicated()].copy()
    drop_now = [column for column in DROP_COLUMNS if column in cleaned.columns]
    unnamed = [column for column in cleaned.columns if str(column).startswith("Unnamed")]
    cleaned = cleaned.drop(columns=drop_now + unnamed)

    if SMILES_COL not in cleaned.columns or TARGET_COL not in cleaned.columns:
        raise ValueError(
            f"Descriptor table must include '{SMILES_COL}' and '{TARGET_COL}'."
        )

    cleaned[TARGET_COL] = cleaned[TARGET_COL].map(parse_ki)
    canonical = cleaned[SMILES_COL].map(canonicalize_smiles)
    cleaned[SMILES_COL] = canonical.where(canonical.notna(), cleaned[SMILES_COL])
    cleaned = cleaned.dropna(subset=[SMILES_COL, TARGET_COL])
    cleaned = cleaned[np.isfinite(cleaned[TARGET_COL].to_numpy(dtype=float))]
    cleaned = cleaned.drop_duplicates(subset=[SMILES_COL]).reset_index(drop=True)

    descriptor_columns = _descriptor_columns(cleaned)
    for column in descriptor_columns:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    if cleaned.empty:
        raise ValueError("No rows left after SMILES and Ki cleanup.")

    sparse_limit = SPARSE_FRACTION * len(cleaned)
    missing_limit = MISSING_FRACTION * len(cleaned)
    descriptor_columns = _descriptor_columns(cleaned)
    missing = cleaned[descriptor_columns].isna().sum()
    keep = missing[missing <= sparse_limit].index
    cleaned = cleaned[[SMILES_COL, TARGET_COL, *keep]]

    descriptor_columns = _descriptor_columns(cleaned)
    missing = cleaned[descriptor_columns].isna().sum()
    keep = missing[missing < missing_limit].index
    cleaned = cleaned[[SMILES_COL, TARGET_COL, *keep]]

    descriptor_columns = _descriptor_columns(cleaned)
    if descriptor_columns:
        cleaned[descriptor_columns] = cleaned[descriptor_columns].fillna(
            cleaned[descriptor_columns].median(numeric_only=True)
        )
        cleaned[descriptor_columns] = cleaned[descriptor_columns].astype(float)
        nunique = cleaned[descriptor_columns].nunique(dropna=True)
        constant = nunique[nunique <= 1].index
        cleaned = cleaned.drop(columns=list(constant))

    return cleaned.reset_index(drop=True)


def feature_matrix(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split a cleaned table into numeric descriptors and the Ki target."""
    if TARGET_COL not in frame.columns:
        raise ValueError(f"Target column '{TARGET_COL}' not found.")
    target = frame[TARGET_COL].astype(float)
    features = frame.drop(columns=[TARGET_COL])
    if SMILES_COL in features.columns:
        features = features.drop(columns=[SMILES_COL])
    extra = [column for column in features.columns if str(column).startswith("Unnamed")]
    if extra:
        features = features.drop(columns=extra)
    features = features.apply(pd.to_numeric, errors="coerce").astype(float)
    if features.isna().any().any():
        features = features.fillna(features.median(numeric_only=True))
    constant = features.columns[features.nunique(dropna=True) <= 1]
    features = features.drop(columns=list(constant))
    return features, target


def prepare_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Clean an in-memory descriptor table."""
    return clean_descriptors(frame)


def prepare(
    recompute_descriptors: bool = False,
    output_path: Path | None = None,
    max_rows: int | None = None,
) -> pd.DataFrame:
    """Write the cleaned descriptor table used by training and SHAP."""
    if recompute_descriptors or not DESCRIPTOR_WORKBOOK.exists():
        activity = load_activity_table()
        if max_rows is not None:
            activity = activity.head(max_rows).reset_index(drop=True)
        descriptors = compute_2d_descriptors(activity[SMILES_COL])
        frame = pd.concat(
            [activity.reset_index(drop=True), descriptors.reset_index(drop=True)],
            axis=1,
        )
    else:
        frame = load_descriptor_workbook(nrows=max_rows)

    cleaned = clean_descriptors(frame)
    destination = Path(output_path) if output_path is not None else CLEAN_CSV
    destination.parent.mkdir(parents=True, exist_ok=True)
    ensure_output_dir()
    cleaned.to_csv(destination, index=False)
    print(
        f"Wrote {cleaned.shape[0]} compounds and "
        f"{cleaned.shape[1] - 2} descriptors to {destination}"
    )
    return cleaned


def load_clean_table(path: Path | None = None) -> pd.DataFrame:
    source = Path(path) if path is not None else CLEAN_CSV
    if not source.exists():
        raise FileNotFoundError(
            f"{source} not found. Run `python -m parp_qsar prepare` first."
        )
    return pd.read_csv(source)
