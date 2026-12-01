"""SHAP values and prediction plots for the LASSO random-forest model."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.manifold import TSNE
from sklearn.model_selection import cross_val_predict

from parp_qsar.features import scale_features, select_lasso
from parp_qsar.paths import (
    PREDICTION_PLOT,
    RANDOM_STATE,
    SHAP_PLOT,
    SHAP_SUMMARY_CSV,
    TSNE_PLOT,
    ensure_output_dir,
)
from parp_qsar.prepare import feature_matrix, load_clean_table


def _shap_matrix(shap_values):
    values = shap_values.values if hasattr(shap_values, "values") else shap_values
    if isinstance(values, list):
        values = values[0]
    return np.asarray(values)


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def save_prediction_plot(target: pd.Series, predicted: np.ndarray, path: Path) -> None:
    plt = _pyplot()
    figure = plt.figure(figsize=(8, 6))
    plt.scatter(target, predicted, alpha=0.6, edgecolor="k")
    plt.xlabel("Actual Ki (nM)")
    plt.ylabel("Predicted Ki (nM)")
    plt.title("Random Forest Predictions vs. Actual Ki")
    low = min(float(target.min()), float(predicted.min()))
    high = max(float(target.max()), float(predicted.max()))
    plt.plot([low, high], [low, high], color="red", lw=2)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_tsne_plot(scaled: np.ndarray, index) -> None:
    """3D t-SNE of the standardized descriptor matrix."""
    if len(scaled) < 2:
        raise ValueError("Need at least 2 rows for t-SNE.")
    plt = _pyplot()
    import mpl_toolkits.mplot3d  # noqa: F401

    embedding = TSNE(
        n_components=3,
        perplexity=min(30, len(scaled) - 1),
        learning_rate=200,
        random_state=RANDOM_STATE,
    ).fit_transform(scaled)
    embedded = pd.DataFrame(
        embedding,
        columns=["TSNE1", "TSNE2", "TSNE3"],
        index=index,
    )
    figure = plt.figure(figsize=(10, 7))
    axis = figure.add_subplot(111, projection="3d")
    axis.scatter(
        embedded["TSNE1"],
        embedded["TSNE2"],
        embedded["TSNE3"],
        c=np.linspace(0, 1, len(embedded)),
        cmap="viridis",
        alpha=0.7,
    )
    axis.set_xlabel("t-SNE 1")
    axis.set_ylabel("t-SNE 2")
    axis.set_zlabel("t-SNE 3")
    axis.set_title("3D t-SNE Visualization of Molecular Descriptors")
    figure.tight_layout()
    ensure_output_dir()
    figure.savefig(TSNE_PLOT, dpi=150)
    plt.close(figure)
    print(f"Wrote t-SNE plot to {TSNE_PLOT}")


def explain(data_path: Path | None = None) -> pd.DataFrame:
    """Fit a random forest on LASSO features and write SHAP summaries."""
    import shap

    table = load_clean_table(data_path)
    features, target = feature_matrix(table)
    scaled, _ = scale_features(features)
    lasso_matrix, lasso_names = select_lasso(features, target, scaled=scaled)
    lasso_frame = pd.DataFrame(lasso_matrix, columns=lasso_names, index=features.index)

    model = RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE)
    model.fit(lasso_frame, target)
    predicted = cross_val_predict(model, lasso_frame, target, cv=5, n_jobs=-1)

    explainer = shap.TreeExplainer(model)
    values = _shap_matrix(explainer.shap_values(lasso_frame))
    shap_table = pd.DataFrame(values, columns=lasso_names)
    summary = pd.DataFrame(
        {
            "mean_shap": shap_table.mean(),
            "mean_abs_shap": shap_table.abs().mean(),
        }
    ).sort_values("mean_shap", ascending=False)

    ensure_output_dir()
    summary.to_csv(SHAP_SUMMARY_CSV)
    save_prediction_plot(target, predicted, PREDICTION_PLOT)

    plt = _pyplot()
    plt.figure()
    shap.summary_plot(values, lasso_frame, show=False)
    plt.tight_layout()
    plt.savefig(SHAP_PLOT, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Wrote SHAP summary to {SHAP_SUMMARY_CSV}")
    print(f"Wrote plots to {PREDICTION_PLOT} and {SHAP_PLOT}")
    return summary
