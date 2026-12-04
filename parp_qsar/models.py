"""Cross-validated comparison of regression models on Morgan fingerprints."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, cross_val_predict, cross_validate
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from parp_qsar.features import (
    MORGAN_N_BITS,
    MORGAN_RADIUS,
    correlation_filter,
    fbed_feature_selection,
    morgan_fingerprints,
    murcko_scaffolds,
    names_from_indices,
    omp_feature_selection,
    scaffold_splits,
    scale_features,
    select_pca,
    select_rfe,
    select_rfecv_step,
)
from parp_qsar.paths import (
    COCONUT_CSV,
    COCONUT_TOP_CSV,
    ENRICHMENT_PLOT,
    MORGAN_RF_JOBLIB,
    RANDOM_STATE,
    RANKING_CSV,
    RESULTS_CSV,
    RFE_STEP_CSV,
    SCAFFOLD_ENRICHMENT_PLOT,
    SCAFFOLD_FOLDS_CSV,
    SCAFFOLD_RANKING_CSV,
    SCAFFOLD_RESULTS_CSV,
    SCAFFOLD_RFE_CSV,
    SMILES_COL,
    TARGET_COL,
    ensure_output_dir,
)
from parp_qsar.prepare import feature_matrix, load_activity_table, load_clean_table

# pKi >= 9 is Ki <= 1 nM; pKi >= 8 is Ki <= 10 nM. A 100 nM line (pKi >= 7)
# would mark most of the table as strong and leave enrichment little room.
STRONG_PKI_CUTOFFS = (9.0, 8.0)
ENRICHMENT_FRACTIONS = (0.01, 0.05, 0.10)
PRIMARY_STRONG_PKI = 9.0
BEDROC_ALPHA = 20.0


def ki_nm_to_pki(ki_nm) -> np.ndarray:
    """Convert Ki in nM to pKi. pKi = 9 - log10(Ki_nM) = -log10(Ki in M)."""
    ki = np.asarray(ki_nm, dtype=float)
    if np.any(~np.isfinite(ki) | (ki <= 0)):
        raise ValueError("pKi requires finite Ki values greater than 0 nM.")
    return 9.0 - np.log10(ki)


def _ki_nm_from_pki(pki: float) -> float:
    return float(10 ** (9.0 - pki))


def cv_folds(cv: int = 5) -> KFold:
    """Shuffled K-fold split shared by regression scores and enrichment."""
    return KFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)


def evaluate_model(model, features, target, cv: int = 5) -> dict[str, float]:
    """Return mean RMSE, MAE, and R² from shuffled K-fold cross-validation."""
    folds = cv_folds(cv)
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


def _scaled(model):
    """Scale features inside each training fold."""
    return Pipeline([("scale", StandardScaler()), ("model", model)])


def comparison_models() -> dict:
    """The six regressors compared on every feature set."""
    from xgboost import XGBRegressor

    return {
        "Dummy": DummyRegressor(strategy="mean"),
        "Linear Regression": _scaled(LinearRegression()),
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=1,
            verbosity=0,
        ),
        "Neural Network": _scaled(
            MLPRegressor(
                hidden_layer_sizes=(100,),
                max_iter=500,
                random_state=RANDOM_STATE,
            )
        ),
        "SVR": _scaled(SVR(kernel="rbf", C=1.0, epsilon=0.1)),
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
        print(
            f"{name} ({feature_set}, pKi): "
            f"RMSE = {scores['RMSE']:.3f}, MAE = {scores['MAE']:.3f}, "
            f"R² = {scores['R²']:.3f}"
        )
        rows.append({"Features": feature_set, "Target": "pKi", "Model": name, **scores})
    return pd.DataFrame(rows)


def _slice_size(n_compounds: int, fraction: float) -> int:
    """Smallest slice that covers at least `fraction` of the ranked list."""
    return max(1, int(np.ceil(fraction * n_compounds)))


def _ranked_hits(is_strong: np.ndarray, predicted: np.ndarray, fraction: float) -> tuple[int, int]:
    """Return (slice size, strong binders in the highest predicted-pKi slice)."""
    k = _slice_size(len(is_strong), fraction)
    order = np.argsort(-np.asarray(predicted, dtype=float), kind="mergesort")
    hits = int(np.sum(is_strong[order[:k]]))
    return k, hits


def enrichment_factor(is_strong: np.ndarray, predicted: np.ndarray, fraction: float) -> float:
    """Enrichment of strong binders in the top slice of a highest-pKi ranking.

    A random ranking scores 1. The factor is
    (strong binders in the slice / slice size) / (strong binders / all compounds).
    """
    n_compounds = len(is_strong)
    n_strong = int(np.sum(is_strong))
    if n_compounds == 0 or n_strong == 0:
        return float("nan")
    k, hits = _ranked_hits(is_strong, predicted, fraction)
    return float((hits / k) / (n_strong / n_compounds))


def strong_binder_auc(is_strong: np.ndarray, predicted: np.ndarray) -> float:
    """ROC AUC for the strong-binder label, using predicted pKi as the score."""
    labels = np.asarray(is_strong, dtype=bool)
    if labels.sum() == 0 or labels.sum() == len(labels) or _is_constant(predicted):
        return 0.5 if 0 < labels.sum() < len(labels) else float("nan")
    return float(roc_auc_score(labels, np.asarray(predicted, dtype=float)))


def _is_constant(predicted: np.ndarray) -> bool:
    values = np.asarray(predicted, dtype=float)
    return not np.isfinite(values).any() or float(np.nanmax(values) - np.nanmin(values)) <= 1e-12


def _position_weights(ranks: np.ndarray, n: int, alpha: float) -> np.ndarray:
    return np.exp(-alpha * np.asarray(ranks, dtype=float) / n)


def _rie(ranks: np.ndarray, n: int, alpha: float) -> float:
    """Robust initial enhancement. A random ranking has RIE 1."""
    observed = float(np.mean(_position_weights(ranks, n, alpha)))
    random_mean = float(np.mean(_position_weights(np.arange(1, n + 1), n, alpha)))
    return observed / random_mean


def _bedroc_from_ranks(ranks: np.ndarray, n: int, n_positive: int, alpha: float) -> float:
    """Normalize RIE to the [0, 1] BEDROC range for this active count."""
    rie = _rie(ranks, n, alpha)
    best = _rie(np.arange(1, n_positive + 1), n, alpha)
    worst = _rie(np.arange(n - n_positive + 1, n + 1), n, alpha)
    if best == worst:
        return float("nan")
    return float((rie - worst) / (best - worst))


def random_bedroc(n: int, n_positive: int, alpha: float = BEDROC_ALPHA) -> float:
    """BEDROC of a ranking with no information, where RIE is 1."""
    if n_positive <= 0 or n_positive >= n:
        return float("nan")
    best = _rie(np.arange(1, n_positive + 1), n, alpha)
    worst = _rie(np.arange(n - n_positive + 1, n + 1), n, alpha)
    if best == worst:
        return float("nan")
    return float((1.0 - worst) / (best - worst))


def bedroc_score(
    is_strong: np.ndarray,
    predicted: np.ndarray,
    alpha: float = BEDROC_ALPHA,
) -> float:
    """BEDROC for the strong-binder label. Higher predicted pKi ranks first."""
    labels = np.asarray(is_strong, dtype=bool)
    n = len(labels)
    n_positive = int(labels.sum())
    if n_positive == 0 or n_positive == n:
        return float("nan")
    if _is_constant(predicted):
        return random_bedroc(n, n_positive, alpha)
    order = np.argsort(-np.asarray(predicted, dtype=float), kind="mergesort")
    ranks = np.flatnonzero(labels[order]) + 1
    return _bedroc_from_ranks(ranks, n, n_positive, alpha)


def average_precision(is_strong: np.ndarray, predicted: np.ndarray) -> float:
    """PR AUC. A constant score has average precision equal to the positive rate."""
    labels = np.asarray(is_strong, dtype=bool)
    if labels.sum() == 0 or labels.sum() == len(labels):
        return float("nan")
    if _is_constant(predicted):
        return float(labels.mean())
    return float(average_precision_score(labels, np.asarray(predicted, dtype=float)))


def cutoff_f1(is_strong: np.ndarray, predicted: np.ndarray, cutoff: float) -> float:
    """F1 when a compound is called strong at predicted pKi >= cutoff."""
    predicted_strong = np.asarray(predicted, dtype=float) >= cutoff
    return float(f1_score(np.asarray(is_strong, dtype=bool), predicted_strong, zero_division=0))


def regression_scores(target, predicted: np.ndarray) -> dict[str, float]:
    """RMSE, MAE, and R² on one pooled out-of-fold prediction vector."""
    observed = np.asarray(target, dtype=float)
    prediction = np.asarray(predicted, dtype=float)
    return {
        "RMSE": float(np.sqrt(mean_squared_error(observed, prediction))),
        "MAE": float(mean_absolute_error(observed, prediction)),
        "R²": float(r2_score(observed, prediction)),
    }


def out_of_fold_predictions(model, features, target, cv: int = 5) -> np.ndarray:
    return cross_val_predict(model, features, target, cv=cv_folds(cv), n_jobs=-1)


def record_model_scores(
    feature_set: str,
    observed: np.ndarray,
    name: str,
    predicted: np.ndarray,
    ranking_score: np.ndarray,
    regression_rows: list[dict],
    ranking_rows: list[dict],
) -> None:
    """Append pooled regression and ranking metrics for one prediction vector."""
    scores = regression_scores(observed, predicted)
    regression_rows.append(
        {"Features": feature_set, "Target": "pKi", "Model": name, **scores}
    )
    print(
        f"{name} ({feature_set}, pKi): "
        f"RMSE = {scores['RMSE']:.3f}, MAE = {scores['MAE']:.3f}, "
        f"R² = {scores['R²']:.3f}"
    )
    for cutoff in STRONG_PKI_CUTOFFS:
        is_strong = observed >= cutoff
        constant = _is_constant(ranking_score)
        roc = strong_binder_auc(is_strong, ranking_score)
        precision_recall = average_precision(is_strong, ranking_score)
        bedroc = bedroc_score(is_strong, ranking_score)
        f1 = cutoff_f1(is_strong, ranking_score, cutoff)
        ki_cutoff = _ki_nm_from_pki(cutoff)
        n_strong = int(np.sum(is_strong))
        for fraction in ENRICHMENT_FRACTIONS:
            if constant:
                factor = 1.0
                k = _slice_size(len(is_strong), fraction)
                hits = int(round(factor * k * n_strong / len(is_strong))) if n_strong else 0
            else:
                k, hits = _ranked_hits(is_strong, ranking_score, fraction)
                factor = enrichment_factor(is_strong, ranking_score, fraction)
            ranking_rows.append(
                {
                    "Features": feature_set,
                    "Model": name,
                    "pKi cutoff": cutoff,
                    "Ki cutoff (nM)": ki_cutoff,
                    "Fraction screened": fraction,
                    "Enrichment factor": factor,
                    "ROC AUC": roc,
                    "PR AUC": precision_recall,
                    "BEDROC": bedroc,
                    "F1": f1,
                    "Strong binders recovered": hits,
                    "Slice size": k,
                    "Strong binders": n_strong,
                    "Compounds": len(observed),
                }
            )
        print(
            f"{name} ({feature_set}, Ki ≤ {ki_cutoff:g} nM): "
            f"EF@1% = {_factor_at(ranking_rows, name, feature_set, ki_cutoff, 0.01):.2f}, "
            f"EF@5% = {_factor_at(ranking_rows, name, feature_set, ki_cutoff, 0.05):.2f}, "
            f"EF@10% = {_factor_at(ranking_rows, name, feature_set, ki_cutoff, 0.10):.2f}, "
            f"ROC AUC = {roc:.2f}, PR AUC = {precision_recall:.2f}, "
            f"BEDROC = {bedroc:.2f}, F1 = {f1:.2f}"
        )


def _ranking_score(name: str, predicted: np.ndarray) -> np.ndarray:
    """A mean dummy has no compound ranking. Fold means are sampling noise."""
    if name == "Dummy":
        return np.full(len(predicted), float(np.mean(predicted)))
    return predicted


def score_saved_predictions(
    feature_set: str,
    target,
    predictions: dict[str, np.ndarray],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score regression and ranking metrics from pooled prediction vectors."""
    observed = np.asarray(target, dtype=float)
    regression_rows: list[dict] = []
    ranking_rows: list[dict] = []
    for name, predicted in predictions.items():
        record_model_scores(
            feature_set,
            observed,
            name,
            predicted,
            _ranking_score(name, predicted),
            regression_rows,
            ranking_rows,
        )
    return pd.DataFrame(regression_rows), pd.DataFrame(ranking_rows)


def score_feature_set(feature_set: str, features, target, models: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Fit each model once per fold and score regression and ranking metrics."""
    predictions: dict[str, np.ndarray] = {}
    for name, model in models.items():
        predictions[name] = out_of_fold_predictions(model, features, target)
    regression, ranking = score_saved_predictions(feature_set, target, predictions)
    return regression, ranking, predictions


def _factor_at(rows: list[dict], model: str, feature_set: str, ki_cutoff: float, fraction: float) -> float:
    for row in reversed(rows):
        if (
            row["Model"] == model
            and row["Features"] == feature_set
            and row["Ki cutoff (nM)"] == ki_cutoff
            and row["Fraction screened"] == fraction
        ):
            return float(row["Enrichment factor"])
    raise KeyError((model, feature_set, ki_cutoff, fraction))


def score_strong_binder_enrichment(
    models: dict,
    features,
    target,
    cv: int = 5,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Score out-of-fold enrichment for each regressor.

    Each compound is predicted by a model that did not train on it. Ranking
    uses those predictions directly: a higher predicted pKi is a higher rank.
    The second return value is the random-forest prediction vector.
    """
    observed = np.asarray(target, dtype=float)
    predictions: dict[str, np.ndarray] = {}
    folds = cv_folds(cv)
    for name, model in models.items():
        predictions[name] = cross_val_predict(
            model,
            features,
            target,
            cv=folds,
            n_jobs=-1,
        )

    rows = []
    for name, predicted in predictions.items():
        for cutoff in STRONG_PKI_CUTOFFS:
            is_strong = observed >= cutoff
            auc = strong_binder_auc(is_strong, predicted)
            n_strong = int(np.sum(is_strong))
            ki_cutoff = _ki_nm_from_pki(cutoff)
            for fraction in ENRICHMENT_FRACTIONS:
                k, hits = _ranked_hits(is_strong, predicted, fraction)
                rows.append(
                    {
                        "Model": name,
                        "pKi cutoff": cutoff,
                        "Ki cutoff (nM)": ki_cutoff,
                        "Fraction screened": fraction,
                        "Enrichment factor": enrichment_factor(is_strong, predicted, fraction),
                        "ROC AUC": auc,
                        "Strong binders recovered": hits,
                        "Slice size": k,
                        "Strong binders": n_strong,
                        "Compounds": len(observed),
                    }
                )
    if "Random Forest" not in predictions:
        raise RuntimeError("Enrichment scoring requires the random forest model.")
    return pd.DataFrame(rows), predictions["Random Forest"]


def _print_enrichment(table: pd.DataFrame) -> None:
    grouped = table.groupby(["Model", "Ki cutoff (nM)"], sort=False)
    for (model, cutoff), group in grouped:
        factors = {
            float(row["Fraction screened"]): float(row["Enrichment factor"])
            for _, row in group.iterrows()
        }
        auc = float(group["ROC AUC"].iloc[0])
        print(
            f"{model} (Ki ≤ {cutoff:g} nM): "
            f"EF@1% = {factors[0.01]:.2f}, EF@5% = {factors[0.05]:.2f}, "
            f"EF@10% = {factors[0.10]:.2f}, ROC AUC = {auc:.2f}"
        )


def save_enrichment_plot(
    target,
    predicted: np.ndarray,
    path: Path,
    cutoff: float = PRIMARY_STRONG_PKI,
) -> None:
    """Cumulative gain curve for recovering strong binders from predicted pKi."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    observed = np.asarray(target, dtype=float)
    is_strong = observed >= cutoff
    n_strong = int(np.sum(is_strong))
    ki_cutoff = _ki_nm_from_pki(cutoff)
    if n_strong == 0:
        raise RuntimeError(f"No compounds have pKi ≥ {cutoff:g} (Ki ≤ {ki_cutoff:g} nM).")

    order = np.argsort(-np.asarray(predicted, dtype=float), kind="mergesort")
    recovered = np.cumsum(is_strong[order]) / n_strong
    screened = np.arange(1, len(observed) + 1) / len(observed)

    figure = plt.figure(figsize=(8, 6))
    plt.plot(screened, recovered, label="Random Forest", lw=2)
    plt.plot([0, 1], [0, 1], color="red", lw=2, linestyle="--", label="Random")
    plt.xlabel("Fraction of compounds screened")
    plt.ylabel("Fraction of strong binders recovered")
    plt.title(f"Random Forest enrichment of Ki ≤ {ki_cutoff:g} nM binders")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.legend(loc="lower right")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _matrix_for_names(scaled: np.ndarray, feature_names: pd.Index, selected: pd.Index) -> np.ndarray:
    positions = [feature_names.get_loc(name) for name in selected]
    return scaled[:, positions]


def _fit_predict(model, x_train, y_train, x_test) -> np.ndarray:
    estimator = clone(model)
    estimator.fit(x_train, np.asarray(y_train, dtype=float))
    return np.asarray(estimator.predict(x_test), dtype=float)


def _varying_bit_mask(bits: np.ndarray, train_idx: np.ndarray) -> np.ndarray:
    mask = bits[train_idx].std(axis=0) > 0
    if not mask.any():
        raise RuntimeError("Morgan fingerprints have no bits that vary in this training fold.")
    return mask


def train_scaffold(data_path: Path | None = None) -> pd.DataFrame:
    """Score the six regressors with Bemis–Murcko scaffolds held out together.

    Morgan bit masks, the correlation filter, and the RFECV step search are
    fit on the training scaffolds of each fold. The inner RFECV split keeps
    those scaffolds intact. Metrics come from one pooled prediction vector.
    """
    table = load_clean_table(data_path)
    if SMILES_COL not in table.columns or TARGET_COL not in table.columns:
        raise ValueError(
            f"The cleaned table must include '{SMILES_COL}' and '{TARGET_COL}'."
        )
    scaffolds = murcko_scaffolds(table[SMILES_COL])
    fold_ids, splits = scaffold_splits(scaffolds)
    target = pd.Series(ki_nm_to_pki(table[TARGET_COL]), index=table.index, name="pKi")
    observed = target.to_numpy(dtype=float)
    ensure_output_dir()
    pd.DataFrame(
        {
            SMILES_COL: table[SMILES_COL].to_numpy(),
            "Scaffold": scaffolds.to_numpy(),
            "Fold": fold_ids + 1,
        }
    ).to_csv(SCAFFOLD_FOLDS_CSV, index=False)
    sizes = np.bincount(fold_ids, minlength=len(splits))
    print(
        f"Scaffold split: {scaffolds.nunique()} scaffolds, "
        f"fold sizes {sizes.tolist()}"
    )
    print(f"Wrote scaffold folds to {SCAFFOLD_FOLDS_CSV}")

    bits = morgan_fingerprints(table[SMILES_COL], drop_constant=False)
    descriptors, _ = feature_matrix(table)
    print(
        f"Morgan fingerprints: radius {MORGAN_RADIUS}, {MORGAN_N_BITS} bits, "
        f"constants dropped inside each training fold"
    )
    print(f"Target pKi: mean {target.mean():.2f}, std {float(target.std()):.2f}")

    models = comparison_models()
    morgan_predictions = {name: np.empty(len(observed)) for name in models}
    mordred_predictions = {name: np.empty(len(observed)) for name in models}
    rfe_rows: list[pd.DataFrame] = []

    for fold_number, (train_idx, test_idx) in enumerate(splits, start=1):
        mask = _varying_bit_mask(bits, train_idx)
        morgan_train = bits[train_idx][:, mask]
        morgan_test = bits[test_idx][:, mask]

        train_descriptors = descriptors.iloc[train_idx]
        varying = train_descriptors.columns[train_descriptors.nunique(dropna=True) > 1]
        train_descriptors = train_descriptors.loc[:, varying]
        train_target = target.iloc[train_idx]
        filtered = correlation_filter(train_descriptors, train_target)
        print(
            f"Fold {fold_number}: correlation filter kept {filtered.shape[1]} of "
            f"{descriptors.shape[1]} descriptors"
        )
        inner_scaffolds = scaffolds.iloc[train_idx].reset_index(drop=True)
        _, inner_splits = scaffold_splits(inner_scaffolds)
        selected, comparison = select_rfecv_step(
            filtered,
            train_target,
            cv=inner_splits,
            label=f"Fold {fold_number}",
        )
        comparison.insert(0, "Fold", fold_number)
        rfe_rows.append(comparison)
        pd.concat(rfe_rows, ignore_index=True).to_csv(SCAFFOLD_RFE_CSV, index=False)
        mordred_train = selected.to_numpy(dtype=float)
        mordred_test = (
            descriptors.iloc[test_idx].loc[:, selected.columns].to_numpy(dtype=float)
        )
        print(
            f"Fold {fold_number}: fitting six models on {int(mask.sum())} Morgan bits "
            f"and {selected.shape[1]} descriptors"
        )
        y_train = observed[train_idx]
        for name, model in models.items():
            morgan_predictions[name][test_idx] = _fit_predict(
                model, morgan_train, y_train, morgan_test
            )
            mordred_predictions[name][test_idx] = _fit_predict(
                model, mordred_train, y_train, mordred_test
            )

    print(f"Wrote RFECV step comparison to {SCAFFOLD_RFE_CSV}")
    morgan_regression, morgan_ranking = score_saved_predictions(
        "Morgan", target, morgan_predictions
    )
    descriptor_regression, descriptor_ranking = score_saved_predictions(
        "Mordred", target, mordred_predictions
    )
    results = pd.concat([morgan_regression, descriptor_regression], ignore_index=True)
    ranking = pd.concat([morgan_ranking, descriptor_ranking], ignore_index=True)
    save_enrichment_plot(
        target,
        morgan_predictions["Random Forest"],
        SCAFFOLD_ENRICHMENT_PLOT,
    )
    ranking.to_csv(SCAFFOLD_RANKING_CSV, index=False)
    results.to_csv(SCAFFOLD_RESULTS_CSV, index=False)
    print(f"Wrote ranking results to {SCAFFOLD_RANKING_CSV}")
    print(f"Wrote enrichment plot to {SCAFFOLD_ENRICHMENT_PLOT}")
    print(f"Wrote model comparison to {SCAFFOLD_RESULTS_CSV}")
    return results


def fit_morgan_random_forest(output_path: Path | None = None) -> Path:
    """Fit a Morgan random forest on every inhibitor and save it as joblib.

    Fingerprints are the full radius-2, 2048-bit vectors, including bits that
    do not vary in this table, so a new molecule can be scored with the same
    generator. The target is pKi = 9 - log10(Ki in nM). The saved object is a
    dict with the fitted estimator and those fingerprint settings.
    """
    from joblib import dump

    activity = load_activity_table()
    fingerprints = morgan_fingerprints(activity[SMILES_COL], drop_constant=False)
    target = ki_nm_to_pki(activity[TARGET_COL])
    model = RandomForestRegressor(
        n_estimators=100,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(fingerprints, target)
    training = regression_scores(target, model.predict(fingerprints))
    destination = Path(output_path) if output_path is not None else MORGAN_RF_JOBLIB
    ensure_output_dir()
    dump(
        {
            "model": model,
            "features": "morgan",
            "morgan_radius": MORGAN_RADIUS,
            "morgan_n_bits": MORGAN_N_BITS,
            "target": "pKi",
            "n_compounds": int(len(target)),
        },
        destination,
    )
    print(
        f"Fit random forest on {len(target)} compounds, "
        f"Morgan radius {MORGAN_RADIUS}, {MORGAN_N_BITS} bits"
    )
    print(
        "Training-set fit (not cross-validated): "
        f"RMSE = {training['RMSE']:.3f}, MAE = {training['MAE']:.3f}, "
        f"R² = {training['R²']:.3f}"
    )
    print(f"Wrote model to {destination}")
    return destination


def _morgan_predictions(smiles: pd.Series, model, radius: int, n_bits: int, batch_size: int) -> np.ndarray:
    """Predict pKi for each SMILES. Unparseable rows stay NaN."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.DataStructs import ConvertToNumpyArray

    RDLogger.DisableLog("rdApp.*")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    values = smiles.tolist()
    predicted = np.full(len(values), np.nan, dtype=float)
    for start in range(0, len(values), batch_size):
        chunk = values[start : start + batch_size]
        molecules = []
        kept = []
        for offset, value in enumerate(chunk):
            if not isinstance(value, str) or not value.strip():
                continue
            try:
                molecule = Chem.MolFromSmiles(value)
            except Exception:
                molecule = None
            if molecule is None:
                continue
            molecules.append(molecule)
            kept.append(offset)
        if molecules:
            fingerprints = generator.GetFingerprints(molecules, numThreads=0)
            matrix = np.zeros((len(fingerprints), n_bits), dtype=np.float64)
            for row, fingerprint in enumerate(fingerprints):
                ConvertToNumpyArray(fingerprint, matrix[row])
            predicted[start + np.asarray(kept)] = model.predict(matrix)
        done = min(start + batch_size, len(values))
        print(f"Scored {done} / {len(values)} compounds")
    return predicted


def rank_library(
    library_path: Path | None = None,
    model_path: Path | None = None,
    output_path: Path | None = None,
    fraction: float = 0.01,
    batch_size: int = 20000,
) -> pd.DataFrame:
    """Rank a SMILES library by predicted pKi and keep the top fraction.

    The default library is ``data/coconut.csv``. Ranking uses the Morgan
    random forest saved by ``fit``. A higher predicted pKi is a better rank.
    The slice is the same size as the enrichment screen: enough compounds to
    cover at least ``fraction`` of the library.
    """
    from joblib import load

    if not 0 < fraction <= 1:
        raise ValueError("fraction must be between 0 and 1.")
    source = Path(library_path) if library_path is not None else COCONUT_CSV
    weights = Path(model_path) if model_path is not None else MORGAN_RF_JOBLIB
    if not source.exists():
        raise FileNotFoundError(f"Compound library not found at {source}.")
    if not weights.exists():
        raise FileNotFoundError(
            f"Model not found at {weights}. Run `python -m parp_qsar fit` first."
        )
    library = pd.read_csv(source)
    if "smiles" not in library.columns:
        raise ValueError(f"{source} must include a 'smiles' column.")
    bundle = load(weights)
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError(f"{weights} does not contain the Morgan random forest bundle.")
    model = bundle["model"]
    radius = int(bundle.get("morgan_radius", MORGAN_RADIUS))
    n_bits = int(bundle.get("morgan_n_bits", MORGAN_N_BITS))
    predicted = _morgan_predictions(library["smiles"], model, radius, n_bits, batch_size)
    scored = np.isfinite(predicted)
    n_scored = int(scored.sum())
    if n_scored == 0:
        raise RuntimeError(f"No SMILES in {source} could be parsed.")
    k = min(_slice_size(len(library), fraction), n_scored)
    order = np.flatnonzero(scored)[np.argsort(-predicted[scored], kind="mergesort")]
    chosen = order[:k]
    identifier = (
        library["identifier"]
        if "identifier" in library.columns
        else pd.Series(np.arange(len(library)), index=library.index)
    )
    top = pd.DataFrame(
        {
            "rank": np.arange(1, k + 1),
            "identifier": identifier.iloc[chosen].to_numpy(),
            "smiles": library["smiles"].iloc[chosen].to_numpy(),
            "predicted_pKi": predicted[chosen],
            "predicted_Ki_nM": 10.0 ** (9.0 - predicted[chosen]),
        }
    )
    destination = Path(output_path) if output_path is not None else COCONUT_TOP_CSV
    ensure_output_dir()
    top.to_csv(destination, index=False)
    print(
        f"Scored {n_scored} of {len(library)} compounds "
        f"({len(library) - n_scored} SMILES could not be parsed)"
    )
    print(
        f"Top {fraction:.0%} is {k} compounds: "
        f"predicted pKi {top['predicted_pKi'].iloc[-1]:.3f} to {top['predicted_pKi'].iloc[0]:.3f} "
        f"(Ki {top['predicted_Ki_nM'].iloc[0]:.3g} to {top['predicted_Ki_nM'].iloc[-1]:.3g} nM)"
    )
    print(f"Wrote ranked compounds to {destination}")
    return top


def train(
    data_path: Path | None = None,
    pca: bool = False,
    rfe: bool = False,
    fbed: bool = False,
    omp: bool = False,
    svr: bool = False,
    tsne: bool = False,
    run_shap: bool = False,
    scaffold: bool = False,
) -> pd.DataFrame:
    """Compare Morgan fingerprints with RFECV descriptors on six regressors.

    Both feature sets are scored on pKi, where pKi = 9 - log10(Ki in nM).
    Descriptors are correlation-filtered at |r| > 0.95 and then reduced with
    the RFECV step size whose cross-validated R² is best. Every metric comes
    from one out-of-fold prediction vector. PCA, FBED, OMP, t-SNE, and SHAP
    remain optional additions. ``scaffold`` holds out whole Bemis–Murcko
    scaffolds and refits feature selection inside each training fold.
    """
    if scaffold:
        return train_scaffold(data_path)

    table = load_clean_table(data_path)
    if SMILES_COL not in table.columns or TARGET_COL not in table.columns:
        raise ValueError(
            f"The cleaned table must include '{SMILES_COL}' and '{TARGET_COL}'."
        )
    fingerprints = morgan_fingerprints(table[SMILES_COL])
    target = pd.Series(ki_nm_to_pki(table[TARGET_COL]), index=table.index, name="pKi")
    print(
        f"Morgan fingerprints: radius {MORGAN_RADIUS}, {MORGAN_N_BITS} bits, "
        f"{fingerprints.shape[1]} vary in this table"
    )
    print(f"Target pKi: mean {target.mean():.2f}, std {float(target.std()):.2f}")

    descriptors, _ = feature_matrix(table)
    filtered = correlation_filter(descriptors, target)
    print(
        f"Correlation filter kept {filtered.shape[1]} of "
        f"{descriptors.shape[1]} descriptors"
    )
    selected, step_comparison = select_rfecv_step(filtered, target)
    ensure_output_dir()
    step_comparison.to_csv(RFE_STEP_CSV, index=False)
    print(f"Wrote RFECV step comparison to {RFE_STEP_CSV}")

    models = comparison_models()
    morgan_regression, morgan_ranking, morgan_predictions = score_feature_set(
        "Morgan", fingerprints, target, models
    )
    descriptor_regression, descriptor_ranking, _ = score_feature_set(
        "Mordred", selected, target, models
    )
    results = pd.concat([morgan_regression, descriptor_regression], ignore_index=True)
    ranking = pd.concat([morgan_ranking, descriptor_ranking], ignore_index=True)

    save_enrichment_plot(target, morgan_predictions["Random Forest"], ENRICHMENT_PLOT)
    ranking.to_csv(RANKING_CSV, index=False)
    print(f"Wrote ranking results to {RANKING_CSV}")
    print(f"Wrote enrichment plot to {ENRICHMENT_PLOT}")

    needs_descriptors = pca or rfe or fbed or omp or tsne
    features = target
    scaled = None
    if needs_descriptors:
        features, _ = feature_matrix(table)
        if features.shape[1] == 0:
            raise RuntimeError("The cleaned table has no descriptor columns.")
        scaled, _ = scale_features(features)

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
