"""Cross-validated comparison of regression models on selected descriptors."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_validate
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR

from parp_qsar.features import (
    names_from_indices,
    omp_feature_selection,
    scale_features,
    select_lasso,
    select_pca,
    select_rfe,
    fbed_feature_selection,
)
from parp_qsar.paths import LASSO_FEATURES_CSV, RANDOM_STATE, RESULTS_CSV, ensure_output_dir
from parp_qsar.prepare import feature_matrix, load_clean_table


def evaluate_model(model, features, target, cv: int = 5) -> dict[str, float]:
    """Return mean RMSE, MAE, and R² from shuffled K-fold cross-validation."""
    folds = KFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)
    mse_scores = cross_validate(
        model,
        features,
        target,
        scoring="neg_mean_squared_error",
        cv=folds,
        n_jobs=-1,
    )
    mae_scores = cross_validate(
        model,
        features,
        target,
        scoring="neg_mean_absolute_error",
        cv=folds,
        n_jobs=-1,
    )
    r2_scores = cross_validate(
        model,
        features,
        target,
        scoring="r2",
        cv=folds,
        n_jobs=-1,
    )
    return {
        "RMSE": float(np.mean(np.sqrt(-mse_scores["test_score"]))),
        "MAE": float(np.mean(-mae_scores["test_score"])),
        "R²": float(np.mean(r2_scores["test_score"])),
    }


def regression_models(include_svr: bool = False) -> dict:
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            random_state=RANDOM_STATE,
        ),
        "Neural Network": MLPRegressor(
            hidden_layer_sizes=(100,),
            max_iter=500,
            random_state=RANDOM_STATE,
        ),
    }
    if include_svr:
        models["SVR"] = SVR(kernel="rbf", C=1.0, epsilon=0.1)
    return models


def compare_models(features, target, feature_set: str, include_svr: bool = False) -> pd.DataFrame:
    rows = []
    for name, model in regression_models(include_svr=include_svr).items():
        scores = evaluate_model(model, features, target)
        rows.append({"Features": feature_set, "Model": name, **scores})
        print(
            f"{name} ({feature_set}): "
            f"RMSE = {scores['RMSE']:.2f}, MAE = {scores['MAE']:.2f}, "
            f"R² = {scores['R²']:.2f}"
        )
    return pd.DataFrame(rows)


def _matrix_for_names(scaled: np.ndarray, feature_names: pd.Index, selected: pd.Index) -> np.ndarray:
    positions = [feature_names.get_loc(name) for name in selected]
    return scaled[:, positions]


def train(
    data_path: Path | None = None,
    pca: bool = False,
    rfe: bool = False,
    fbed: bool = False,
    omp: bool = False,
    svr: bool = False,
    tsne: bool = False,
    run_shap: bool = False,
) -> pd.DataFrame:
    """Standardize descriptors, select features, and compare regressors.

    The default run is LASSO plus linear regression, random forest, and a
    one-hidden-layer network. PCA, RFE, FBED, OMP, SVR, t-SNE, and SHAP are
    optional because they repeat work already covered by that comparison or
    are much slower.
    """
    table = load_clean_table(data_path)
    features, target = feature_matrix(table)
    if features.shape[1] == 0:
        raise RuntimeError("The cleaned table has no descriptor columns.")

    scaled, _ = scale_features(features)
    lasso_matrix, lasso_names = select_lasso(features, target, scaled=scaled)
    print(f"LASSO selected {len(lasso_names)} features")

    results = compare_models(lasso_matrix, target, "LASSO", include_svr=svr)

    ensure_output_dir()
    pd.Series(lasso_names, name="feature").to_csv(LASSO_FEATURES_CSV, index=False)

    if pca:
        components, pca_model = select_pca(scaled)
        print(f"PCA components for 95% variance: {pca_model.n_components_}")
        results = pd.concat(
            [results, compare_models(components, target, "PCA", include_svr=svr)],
            ignore_index=True,
        )

    if rfe:
        rfe_names = select_rfe(scaled, target, features.columns)
        print(f"RFE selected {len(rfe_names)} features")
        rfe_matrix = _matrix_for_names(scaled, features.columns, rfe_names)
        results = pd.concat(
            [results, compare_models(rfe_matrix, target, "RFE", include_svr=svr)],
            ignore_index=True,
        )

    if fbed:
        indices, score = fbed_feature_selection(scaled, target, max_features=1000)
        fbed_names = names_from_indices(features.columns, indices)
        print(f"FBED selected {len(fbed_names)} features (CV R² = {score:.3f})")
        results = pd.concat(
            [
                results,
                compare_models(scaled[:, indices], target, "FBED", include_svr=svr),
            ],
            ignore_index=True,
        )

    if omp:
        indices, _, _ = omp_feature_selection(scaled, target, tol=1e-4, max_features=50)
        omp_names = names_from_indices(features.columns, indices)
        print(f"OMP selected {len(omp_names)} features")
        results = pd.concat(
            [
                results,
                compare_models(scaled[:, indices], target, "OMP", include_svr=True),
            ],
            ignore_index=True,
        )

    results.to_csv(RESULTS_CSV, index=False)
    print(f"Wrote model comparison to {RESULTS_CSV}")

    if tsne:
        from parp_qsar.explain import save_tsne_plot

        save_tsne_plot(scaled, features.index)

    if run_shap:
        from parp_qsar.explain import explain

        explain(data_path=data_path)

    return results
