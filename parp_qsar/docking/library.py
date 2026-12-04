"""FDA-approved PARP inhibitors, and the docking table that includes them."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from parp_qsar.models import ki_nm_to_pki
from parp_qsar.paths import (
    COCONUT_TOP_CSV,
    DOCKING_LIBRARY_CSV,
    REFERENCE_INHIBITORS_CSV,
    SMILES_COL,
    TARGET_COL,
)
from parp_qsar.prepare import canonicalize_smiles, load_activity_table

# FDA-approved PARP inhibitors. Niraparib is also the 7KK5 co-crystal ligand 3JD.
# SMILES are the PubChem isomeric forms.
FDA_INHIBITORS = (
    ("olaparib", "O=C(c1cc(Cc2n[nH]c(=O)c3ccccc23)ccc1F)N1CCN(C(=O)C2CC2)CC1", 0),
    ("rucaparib", "CNCc1ccc(-c2[nH]c3cc(F)cc4c3c2CCNC4=O)cc1", 0),
    ("niraparib", "NC(=O)c1cccc2cn(-c3ccc([C@@H]4CCCNC4)cc3)nc12", 1),
    ("talazoparib", "Cn1ncnc1[C@H]1c2n[nH]c(=O)c3cc(F)cc(c23)N[C@@H]1c1ccc(F)cc1", 0),
)


def _canonical(value) -> str | None:
    smiles = canonicalize_smiles(value)
    if smiles is None:
        return None
    return smiles


def reference_inhibitors() -> pd.DataFrame:
    """Olaparib, rucaparib, niraparib, and talazoparib, with Ki from the activity table."""
    activity = load_activity_table()
    smiles = activity[SMILES_COL].map(_canonical)
    ki = activity[TARGET_COL].astype(float)
    measured: dict[str, float] = {}
    for value, potency in zip(smiles, ki):
        if value and potency > 0 and value not in measured:
            measured[value] = float(potency)

    rows = []
    for name, raw_smiles, cocrystal in FDA_INHIBITORS:
        canonical = _canonical(raw_smiles)
        if canonical is None:
            raise RuntimeError(f"{name} SMILES could not be parsed.")
        rows.append(
            {
                "ligand_id": name,
                "smiles": canonical,
                TARGET_COL: measured.get(canonical, float("nan")),
                "cocrystal": cocrystal,
            }
        )
    frame = pd.DataFrame(rows)
    finite = frame[TARGET_COL].gt(0)
    pki = pd.Series(float("nan"), index=frame.index)
    pki.loc[finite] = ki_nm_to_pki(frame.loc[finite, TARGET_COL])
    frame["pKi"] = pki
    missing = frame.loc[~finite, "ligand_id"].tolist()
    if missing:
        raise RuntimeError(
            "No Ki value in the activity table for: " + ", ".join(missing)
        )
    return frame.loc[:, ["ligand_id", "smiles", TARGET_COL, "pKi", "cocrystal"]]


def write_reference_inhibitors(path: Path | None = None) -> Path:
    destination = Path(path) if path is not None else REFERENCE_INHIBITORS_CSV
    table = reference_inhibitors()
    destination.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(destination, index=False)
    n_crystal = int(table["cocrystal"].sum())
    print(f"Wrote {len(table)} reference inhibitors ({n_crystal} co-crystal) to {destination}")
    return destination


def docking_library(
    screen_path: Path | None = None,
    reference_path: Path | None = None,
) -> pd.DataFrame:
    """One row per canonical SMILES from the COCONUT shortlist and the references.

    A molecule that is in both lists is kept once, with ``set`` equal to
    ``both``. Experimental Ki stays in ``Ki (nM)``; the QSAR score stays in
    ``predicted_pKi``.
    """
    screen_file = Path(screen_path) if screen_path is not None else COCONUT_TOP_CSV
    reference_file = Path(reference_path) if reference_path is not None else REFERENCE_INHIBITORS_CSV
    if not reference_file.exists():
        write_reference_inhibitors(reference_file)
    if not screen_file.exists():
        raise FileNotFoundError(
            f"{screen_file} not found. Run `python -m parp_qsar screen` first."
        )

    screen = pd.read_csv(screen_file)
    references = pd.read_csv(reference_file)
    if "smiles" not in screen.columns:
        raise ValueError(f"{screen_file} must include a smiles column.")
    if "smiles" not in references.columns or TARGET_COL not in references.columns:
        raise ValueError(f"{reference_file} must include smiles and '{TARGET_COL}'.")

    rows: dict[str, dict] = {}
    order: list[str] = []

    def slot(smiles: str) -> dict:
        if smiles not in rows:
            rows[smiles] = {
                "ligand_id": None,
                "smiles": smiles,
                "set": None,
                "predicted_pKi": float("nan"),
                TARGET_COL: float("nan"),
                "cocrystal": 0,
                "_screen": False,
                "_reference": False,
            }
            order.append(smiles)
        return rows[smiles]

    for _, row in screen.iterrows():
        smiles = _canonical(row.get("smiles"))
        if smiles is None:
            continue
        item = slot(smiles)
        item["_screen"] = True
        if item["ligand_id"] is None and pd.notna(row.get("identifier")):
            item["ligand_id"] = str(row["identifier"]).strip()
        if "predicted_pKi" in screen.columns and pd.notna(row.get("predicted_pKi")):
            item["predicted_pKi"] = float(row["predicted_pKi"])

    for _, row in references.iterrows():
        smiles = _canonical(row.get("smiles"))
        if smiles is None:
            continue
        item = slot(smiles)
        item["_reference"] = True
        if pd.notna(row.get(TARGET_COL)):
            item[TARGET_COL] = float(row[TARGET_COL])
        cocrystal = int(row["cocrystal"]) if "cocrystal" in references.columns and pd.notna(row.get("cocrystal")) else 0
        item["cocrystal"] = max(item["cocrystal"], cocrystal)
        if pd.notna(row.get("ligand_id")) and str(row["ligand_id"]).strip():
            item["ligand_id"] = str(row["ligand_id"]).strip()

    records = []
    for smiles in order:
        item = rows[smiles]
        if item["_screen"] and item["_reference"]:
            label = "both"
        elif item["_reference"]:
            label = "reference"
        else:
            label = "screen"
        ligand_id = item["ligand_id"] or smiles
        records.append(
            {
                "ligand_id": ligand_id,
                "smiles": smiles,
                "set": label,
                "predicted_pKi": item["predicted_pKi"],
                TARGET_COL: item[TARGET_COL],
            }
        )
    library = pd.DataFrame(records)
    if library["ligand_id"].duplicated().any():
        library = library.drop_duplicates(subset=["ligand_id"], keep="first").reset_index(drop=True)
    return library


def write_docking_library(
    screen_path: Path | None = None,
    reference_path: Path | None = None,
    output_path: Path | None = None,
) -> Path:
    destination = Path(output_path) if output_path is not None else DOCKING_LIBRARY_CSV
    table = docking_library(screen_path, reference_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(destination, index=False)
    counts = table["set"].value_counts().to_dict()
    print(
        f"Wrote {len(table)} docking ligands to {destination} "
        f"(screen {counts.get('screen', 0)}, reference {counts.get('reference', 0)}, "
        f"both {counts.get('both', 0)})"
    )
    return destination
