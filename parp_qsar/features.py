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
