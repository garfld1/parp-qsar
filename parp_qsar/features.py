"""Feature selection used to compare descriptor subsets."""

import numpy as np
import pandas as pd
from numpy.linalg import lstsq, norm
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import RFECV
from sklearn.linear_model import LassoCV, LinearRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler

from parp_qsar.paths import RANDOM_STATE

# Radius 2 is an ECFP4 fingerprint. 2048 bits is the usual fixed length.
MORGAN_RADIUS = 2
MORGAN_N_BITS = 2048


def morgan_fingerprints(
    smiles: pd.Series,
    radius: int = MORGAN_RADIUS,
    n_bits: int = MORGAN_N_BITS,
    drop_constant: bool = True,
) -> np.ndarray:
    """Return Morgan fingerprint bit vectors, one row per SMILES string.

    Bits that are constant in this table are dropped, since they carry no
    information for the regressors. Set `drop_constant` false to keep every
    bit and drop constants later, inside each training fold.
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.DataStructs import ConvertToNumpyArray

    RDLogger.DisableLog("rdApp.*")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    matrix = np.zeros((len(smiles), n_bits), dtype=np.float64)
    failed = 0
    for row, value in enumerate(smiles.tolist()):
        molecule = Chem.MolFromSmiles(value) if isinstance(value, str) else None
        if molecule is None:
            failed += 1
            continue
        ConvertToNumpyArray(generator.GetFingerprint(molecule), matrix[row])
    if failed:
        raise ValueError(f"{failed} SMILES could not be parsed into Morgan fingerprints.")
    if not drop_constant:
        return matrix
    varying = matrix.std(axis=0) > 0
    if not varying.any():
        raise RuntimeError("Morgan fingerprints have no bits that vary in this table.")
    return matrix[:, varying]


def murcko_scaffolds(smiles: pd.Series) -> pd.Series:
    """Bemis–Murcko scaffold SMILES for the largest fragment of each molecule."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    scaffolds = []
    failed = 0
    for value in smiles.tolist():
        molecule = Chem.MolFromSmiles(value) if isinstance(value, str) else None
        if molecule is None:
            failed += 1
            scaffolds.append(None)
            continue
        fragments = Chem.GetMolFrags(molecule, asMols=True)
        parent = max(fragments, key=lambda fragment: fragment.GetNumAtoms())
        scaffolds.append(MurckoScaffold.MurckoScaffoldSmiles(mol=parent))
    if failed:
        raise ValueError(f"{failed} SMILES could not be parsed for a Murcko scaffold.")
    return pd.Series(scaffolds, index=smiles.index, name="Scaffold")


def scaffold_fold_ids(scaffolds: pd.Series, n_splits: int = 5) -> np.ndarray:
    """Assign each scaffold to one fold, largest scaffolds first.

    The next scaffold goes to the fold that currently holds the fewest
    compounds. Equal fold sizes go to the earlier fold.
    """
    if n_splits < 2:
        raise ValueError("Scaffold validation needs at least two folds.")
    labels = np.asarray(scaffolds.to_numpy())
    if pd.isna(labels).any():
        raise ValueError("Every compound needs a Murcko scaffold label.")
    unique, counts = np.unique(labels, return_counts=True)
    order = np.lexsort((unique.astype(str), -counts))
    fold_counts = np.zeros(n_splits, dtype=int)
    assigned: dict = {}
    for index in order:
        fold = int(np.argmin(fold_counts))
        assigned[unique[index]] = fold
        fold_counts[fold] += int(counts[index])
    return np.fromiter((assigned[label] for label in labels), dtype=int, count=len(labels))


def scaffold_splits(
    scaffolds: pd.Series,
    n_splits: int = 5,
) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """Return fold ids and train/test indices that keep every scaffold intact."""
    fold_ids = scaffold_fold_ids(scaffolds, n_splits=n_splits)
    labels = np.asarray(scaffolds.to_numpy())
    splits = []
    covered = np.zeros(len(labels), dtype=bool)
    for fold in range(n_splits):
        test_idx = np.flatnonzero(fold_ids == fold)
        train_idx = np.flatnonzero(fold_ids != fold)
        if len(test_idx) == 0 or len(train_idx) == 0:
            raise RuntimeError(f"Scaffold fold {fold} is empty.")
        if set(labels[test_idx]) & set(labels[train_idx]):
            raise RuntimeError("A scaffold appears on both sides of a fold.")
        if covered[test_idx].any():
            raise RuntimeError("A compound is assigned to more than one test fold.")
        covered[test_idx] = True
        splits.append((train_idx, test_idx))
    if not covered.all():
        raise RuntimeError("Scaffold folds do not cover every compound.")
    return fold_ids, splits


def scale_features(features: pd.DataFrame) -> tuple[np.ndarray, StandardScaler]:
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)
    return scaled, scaler


def select_pca(scaled: np.ndarray, variance: float = 0.95) -> tuple[np.ndarray, PCA]:
    """Keep enough components to explain `variance` of the scaled descriptors."""
    pca = PCA(n_components=variance, random_state=RANDOM_STATE)
    return pca.fit_transform(scaled), pca


def select_lasso(
    features: pd.DataFrame,
    target: pd.Series,
    scaled: np.ndarray | None = None,
) -> tuple[np.ndarray, pd.Index]:
    """Select descriptors with a non-zero LassoCV coefficient."""
    if scaled is None:
        scaled, _ = scale_features(features)
    lasso = LassoCV(cv=5, random_state=RANDOM_STATE).fit(scaled, target)
    mask = lasso.coef_ != 0
    names = features.columns[mask]
    if len(names) == 0:
        raise RuntimeError("LASSO selected no features.")
    return scaled[:, mask], names


CORRELATION_THRESHOLD = 0.95
RFE_STEPS = (10, 25, 50, 100)
RFE_SCORE_TOLERANCE = 0.01


def correlation_filter(
    features: pd.DataFrame,
    target: pd.Series,
    threshold: float = CORRELATION_THRESHOLD,
) -> pd.DataFrame:
    """Drop descriptors with |r| above `threshold` against one already kept.

    Descriptors are considered from the strongest absolute correlation with
    the target to the weakest, so the kept column is the one more related
    to potency.
    """
    association = features.corrwith(target.astype(float)).abs().fillna(0.0)
    order = association.sort_values(ascending=False).index
    values = features.to_numpy(dtype=float)
    column_index = {name: i for i, name in enumerate(features.columns)}
    kept: list[int] = []
    for name in order:
        column = values[:, column_index[name]]
        if kept:
            existing = values[:, kept]
            centered = column - column.mean()
            existing_centered = existing - existing.mean(axis=0)
            column_norm = np.linalg.norm(centered)
            existing_norm = np.linalg.norm(existing_centered, axis=0)
            denom = column_norm * existing_norm
            correlation = np.zeros(existing.shape[1])
            valid = denom > 0
            correlation[valid] = np.abs(
                existing_centered[:, valid].T @ centered / denom[valid]
            )
            if np.any(correlation > threshold):
                continue
        kept.append(column_index[name])
    if not kept:
        raise RuntimeError("Correlation filtering removed every descriptor.")
    return features.iloc[:, kept]


def select_rfecv_step(
    features: pd.DataFrame,
    target: pd.Series,
    steps: tuple[int, ...] = RFE_STEPS,
    tolerance: float = RFE_SCORE_TOLERANCE,
    cv=None,
    label: str = "",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare RFECV step sizes and return the chosen descriptor subset.

    The chosen step is the one with the highest mean test R². A step within
    `tolerance` of that score yields to a larger step. `cv` replaces the
    default shuffled 5-fold split, so a scaffold split can be passed in.
    """
    if cv is None:
        from sklearn.model_selection import KFold

        cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    prefix = f"{label}: " if label else ""
    rows = []
    subsets: dict[int, pd.DataFrame] = {}
    for step in steps:
        estimator = RandomForestRegressor(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
        selector = RFECV(
            estimator=estimator,
            step=step,
            cv=cv,
            scoring="r2",
            n_jobs=-1,
            min_features_to_select=1,
        )
        selector.fit(features, target)
        grid = np.asarray(selector.cv_results_["n_features"])
        scores = np.asarray(selector.cv_results_["mean_test_score"], dtype=float)
        matches = np.flatnonzero(grid == selector.n_features_)
        score = float(scores[matches[0]] if len(matches) else np.nanmax(scores))
        chosen_columns = features.columns[selector.support_]
        subsets[step] = features.loc[:, chosen_columns]
        rows.append(
            {
                "Step": step,
                "Features kept": int(selector.n_features_),
                "CV R²": score,
            }
        )
        print(
            f"{prefix}RFECV step {step}: kept {selector.n_features_} descriptors, "
            f"CV R² = {score:.3f}"
        )

    comparison = pd.DataFrame(rows)
    best_score = float(comparison["CV R²"].max())
    near = comparison[comparison["CV R²"] >= best_score - tolerance]
    chosen_step = int(near["Step"].max())
    comparison["Chosen"] = comparison["Step"] == chosen_step
    chosen = subsets[chosen_step]
    print(
        f"{prefix}Chose RFECV step {chosen_step}: {chosen.shape[1]} descriptors, "
        f"CV R² = {float(comparison.loc[comparison['Chosen'], 'CV R²'].iloc[0]):.3f}"
    )
    return chosen, comparison


def select_rfe(scaled: np.ndarray, target: pd.Series, feature_names: pd.Index) -> pd.Index:
    """Recursive feature elimination with a random-forest estimator."""
    estimator = RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE)
    selector = RFECV(estimator=estimator, step=1, cv=5, scoring="r2", n_jobs=-1)
    selector.fit(scaled, target)
    return feature_names[selector.support_]


def fbed_feature_selection(
    features,
    target,
    cv: int = 5,
    scoring: str = "r2",
    early_stop_tol: float = 0.001,
    drop_ratio: float = 0.5,
    max_features: int | None = None,
) -> tuple[list[int], float]:
    """Forward-backward selection with early dropping, as used in the notebooks.

    This searches candidates one feature at a time and is expensive on the
    full descriptor matrix. The training CLI only runs it with ``--fbed``.
    """
    matrix = features.values if isinstance(features, pd.DataFrame) else np.asarray(features)
    response = np.asarray(target, dtype=float)
    n_features = matrix.shape[1]
    selected: list[int] = []
    remaining = list(range(n_features))
    best_score = -np.inf

    while remaining:
        scores = {}
        for feature in remaining:
            current = selected + [feature]
            score = np.mean(
                cross_val_score(
                    LinearRegression(),
                    matrix[:, current],
                    response,
                    cv=cv,
                    scoring=scoring,
                )
            )
            scores[feature] = score

        best_candidate = max(scores, key=scores.get)
        candidate_score = scores[best_candidate]
        if candidate_score > best_score + early_stop_tol:
            best_score = candidate_score
            selected.append(best_candidate)
            remaining.remove(best_candidate)

            correlations = []
            for feature in remaining:
                corr = np.abs(np.corrcoef(matrix[:, feature], response)[0, 1])
                correlations.append(corr)
            if correlations:
                max_corr = max(correlations)
                to_drop = [
                    feature
                    for index, feature in enumerate(remaining)
                    if correlations[index] < drop_ratio * max_corr
                ]
                for feature in to_drop:
                    remaining.remove(feature)
        else:
            break

        if max_features is not None and len(selected) >= max_features:
            break

    improved = True
    while improved and len(selected) > 1:
        improved = False
        for feature in selected.copy():
            temp = selected.copy()
            temp.remove(feature)
            score = np.mean(
                cross_val_score(
                    LinearRegression(),
                    matrix[:, temp],
                    response,
                    cv=cv,
                    scoring=scoring,
                )
            )
            if score > best_score + early_stop_tol:
                selected.remove(feature)
                best_score = score
                improved = True

    return selected, best_score


def omp_feature_selection(
    features,
    target,
    tol: float = 1e-4,
    max_features: int | None = 50,
) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Orthogonal matching pursuit. Defaults to the 50-feature run from the notebooks."""
    matrix = features.values if isinstance(features, pd.DataFrame) else np.asarray(features, dtype=float)
    response = np.asarray(target, dtype=float).copy()
    n_features = matrix.shape[1]
    selected: list[int] = []
    residual = response.copy()
    current_error = norm(residual) ** 2
    coeffs = np.empty(0)
    limit = n_features if max_features is None else max_features

    while len(selected) < limit:
        correlations = np.abs(matrix.T @ residual)
        for index in selected:
            correlations[index] = 0
        best_feature = int(np.argmax(correlations))
        if correlations[best_feature] < tol:
            break

        selected.append(best_feature)
        chosen = matrix[:, selected]
        coeffs, _, _, _ = lstsq(chosen, response, rcond=None)
        new_residual = response - chosen @ coeffs
        new_error = norm(new_residual) ** 2
        if current_error - new_error < tol:
            break
        residual = new_residual
        current_error = new_error

    return selected, coeffs, residual


def names_from_indices(feature_names: pd.Index, indices: list[int]) -> pd.Index:
    if not indices:
        raise RuntimeError("Feature selection returned no features.")
    return feature_names[indices]
