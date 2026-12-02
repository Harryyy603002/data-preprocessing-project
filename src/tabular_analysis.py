"""Reusable statistical and preprocessing helpers for Adult Census Income."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from scipy.stats import chi2
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import BayesianRidge
from sklearn.preprocessing import StandardScaler

RANDOM_SEED = 42


def split_feature_types(frame: pd.DataFrame, target: str = "income"):
    X = frame.drop(columns=[target]).copy()
    numeric = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    return X, numeric, categorical


def _em_mean_cov(X: np.ndarray, max_iter: int = 200, tol: float = 1e-6):
    """Ước lượng EM của vector trung bình và ma trận hiệp phương sai khi có NaN."""
    n, p = X.shape
    miss = np.isnan(X)
    mu = np.nanmean(X, axis=0)
    sigma = np.cov(np.where(miss, mu, X), rowvar=False) + 1e-6 * np.eye(p)
    patterns: dict[tuple, list[int]] = {}
    for i in range(n):
        patterns.setdefault(tuple(miss[i]), []).append(i)
    for _ in range(max_iter):
        s1 = np.zeros(p)
        s2 = np.zeros((p, p))
        for pat, rows in patterns.items():
            m = np.array(pat)
            o = ~m
            rows = np.array(rows)
            xr = np.tile(mu, (len(rows), 1))
            cond_cov = np.zeros((p, p))
            if o.any():
                xr[:, o] = X[np.ix_(rows, np.flatnonzero(o))]
            if m.any():
                if o.any():
                    soo = sigma[np.ix_(o, o)]
                    smo = sigma[np.ix_(m, o)]
                    b = smo @ np.linalg.pinv(soo)
                    xr[:, m] = mu[m] + (xr[:, o] - mu[o]) @ b.T
                    cond_cov[np.ix_(m, m)] = sigma[np.ix_(m, m)] - b @ smo.T
                else:
                    cond_cov[np.ix_(m, m)] = sigma[np.ix_(m, m)]
            s1 += xr.sum(axis=0)
            s2 += xr.T @ xr + len(rows) * cond_cov
        mu_new = s1 / n
        sigma_new = s2 / n - np.outer(mu_new, mu_new)
        delta = max(np.abs(mu_new - mu).max(), np.abs(sigma_new - sigma).max())
        mu, sigma = mu_new, sigma_new
        if delta < tol:
            break
    return mu, sigma, patterns


def little_mcar_test(frame: pd.DataFrame, target: str = "income") -> float:
    """Little's MCAR test (1988), tự cài bằng EM; trả về p-value.

    Biến phân loại được ordinal-code trước (xấp xỉ, cần nêu rõ khi diễn giải).
    """
    x_df = frame.drop(columns=[target], errors="ignore").copy()
    for col in x_df.columns:
        if not pd.api.types.is_numeric_dtype(x_df[col]):
            codes = pd.Series(pd.Categorical(x_df[col]).codes, index=x_df.index, dtype="float64")
            codes.loc[codes == -1] = np.nan
            x_df[col] = codes
    x_df = x_df.replace([np.inf, -np.inf], np.nan).astype(float)
    if not x_df.isna().any().any():
        raise ValueError("Little's MCAR test cần dữ liệu có giá trị thiếu.")
    x_df = x_df.loc[:, x_df.nunique(dropna=True) > 1]  # bỏ cột hằng
    x = x_df.to_numpy()
    n, p = x.shape
    mu, sigma, patterns = _em_mean_cov(x)
    d2, observed_total = 0.0, 0
    for pat, rows in patterns.items():
        o = ~np.array(pat)
        k = int(o.sum())
        if k == 0:
            continue
        observed_total += k
        xbar = x[np.ix_(rows, np.flatnonzero(o))].mean(axis=0)
        diff = xbar - mu[o]
        d2 += len(rows) * float(diff @ np.linalg.pinv(sigma[np.ix_(o, o)]) @ diff)
    df = observed_total - p
    if df <= 0:
        raise ValueError("Không đủ pattern thiếu khác nhau để chạy Little's test.")
    return float(chi2.sf(d2, df))

def compare_numeric_imputers(
    frame: pd.DataFrame,
    numeric_columns: list[str],
    missing_rate: float = 0.10,
    random_state: int = RANDOM_SEED,
    n_repeats: int = 5,
    return_per_feature: bool = False,
):
    """Benchmark seven numeric imputers on repeated, shared MCAR masks.

    The primary comparison is macro-NRMSE: RMSE is computed separately for each
    feature, divided by that feature's training-sample standard deviation, then
    averaged across features. This prevents large-scale columns (e.g. ``fnlwgt``)
    from dominating the ranking. Pooled raw RMSE is retained as a descriptive
    quantity only. Every method receives exactly the same artificial mask in a
    repeat. Optionally return a per-feature detail table.
    """
    from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
    from sklearn.linear_model import BayesianRidge
    from sklearn.preprocessing import StandardScaler

    if not 0 < missing_rate < 1:
        raise ValueError("missing_rate phải nằm trong (0, 1).")
    if n_repeats < 2:
        raise ValueError("Nên dùng ít nhất hai lần lặp để đánh giá độ ổn định.")

    complete = frame[numeric_columns].dropna().copy()
    if len(complete) < 100:
        raise ValueError("Không đủ dòng numeric complete để benchmark imputation.")
    if len(complete) > 12_000:
        complete = complete.sample(12_000, random_state=random_state)

    truth = complete.to_numpy(dtype=float)
    feature_scales = np.nanstd(truth, axis=0, ddof=1)
    feature_scales = np.where(feature_scales > 1e-12, feature_scales, np.nan)
    methods = ["Mean", "Median", "Mode", "KNN (k=3)", "KNN (k=5)", "KNN (k=10)", "MICE / IterativeImputer"]
    records: list[dict] = []

    for repeat in range(n_repeats):
        seed = random_state + repeat
        rng = np.random.default_rng(seed)
        mask = rng.random(truth.shape) < missing_rate
        # Guard against an unlikely empty mask in a very small experiment.
        if not mask.any():
            mask.flat[int(rng.integers(mask.size))] = True
        corrupted = truth.copy()
        corrupted[mask] = np.nan

        restored_by_method: dict[str, np.ndarray] = {}
        for name, strategy in (("Mean", "mean"), ("Median", "median"), ("Mode", "most_frequent")):
            restored_by_method[name] = SimpleImputer(strategy=strategy).fit_transform(corrupted)

        # StandardScaler estimates each column's location/scale from observed
        # values only; NaNs are preserved for KNNImputer and restored afterward.
        knn_scaler = StandardScaler()
        corrupted_scaled = knn_scaler.fit_transform(corrupted)
        for k in (3, 5, 10):
            imputer = KNNImputer(n_neighbors=k, weights="distance")
            restored_scaled = imputer.fit_transform(corrupted_scaled)
            restored_by_method[f"KNN (k={k})"] = knn_scaler.inverse_transform(restored_scaled)

        mice_scaler = StandardScaler()
        mice_scaled = mice_scaler.fit_transform(corrupted)
        mice = IterativeImputer(
            estimator=BayesianRidge(), max_iter=20, initial_strategy="median",
            random_state=seed, skip_complete=True, tol=1e-3,
        )
        restored_mice = mice.fit_transform(mice_scaled)
        restored_by_method["MICE / IterativeImputer"] = mice_scaler.inverse_transform(restored_mice)

        for method in methods:
            restored = restored_by_method[method]
            per_feature_rmse = []
            per_feature_nrmse = []
            for j, column in enumerate(numeric_columns):
                feature_mask = mask[:, j]
                if not feature_mask.any():
                    continue
                rmse = float(np.sqrt(np.mean((truth[feature_mask, j] - restored[feature_mask, j]) ** 2)))
                scale = feature_scales[j]
                nrmse = float(rmse / scale) if np.isfinite(scale) else np.nan
                records.append({
                    "repeat": repeat + 1, "method": method, "feature": column,
                    "RMSE": rmse, "NRMSE": nrmse,
                    "n_masked": int(feature_mask.sum()),
                })
                per_feature_rmse.append((rmse, int(feature_mask.sum())))
                if np.isfinite(nrmse):
                    per_feature_nrmse.append(nrmse)
            pooled_count = sum(count for _, count in per_feature_rmse)
            pooled_rmse = float(np.sqrt(sum(rmse ** 2 * count for rmse, count in per_feature_rmse) / pooled_count))
            # A compact record is added separately so summary does not depend on
            # any feature's arbitrary physical unit.
            records.append({
                "repeat": repeat + 1, "method": method, "feature": "__OVERALL__",
                "RMSE": pooled_rmse,
                "NRMSE": float(np.mean(per_feature_nrmse)) if per_feature_nrmse else np.nan,
                "n_masked": pooled_count,
            })

    detail = pd.DataFrame(records)
    feature_detail = detail[detail["feature"] != "__OVERALL__"].copy()
    overall = detail[detail["feature"] == "__OVERALL__"].copy()
    summary = (
        overall.groupby("method", as_index=False)
        .agg(
            RMSE=("RMSE", "mean"),
            RMSE_std=("RMSE", "std"),
            macro_NRMSE=("NRMSE", "mean"),
            macro_NRMSE_std=("NRMSE", "std"),
            repeats=("repeat", "nunique"),
        )
        .sort_values("macro_NRMSE", ascending=True)
        .reset_index(drop=True)
    )
    per_feature = (
        feature_detail.groupby(["method", "feature"], as_index=False)
        .agg(mean_RMSE=("RMSE", "mean"), std_RMSE=("RMSE", "std"),
             mean_NRMSE=("NRMSE", "mean"), std_NRMSE=("NRMSE", "std"))
    )
    if return_per_feature:
        return summary, per_feature
    return summary


def detect_outliers(frame: pd.DataFrame, numeric_columns: list[str], random_state: int = RANDOM_SEED):
    """Compare IQR, Z-score, Isolation Forest, LOF and DBSCAN outlier masks."""
    from sklearn.cluster import DBSCAN
    from sklearn.decomposition import PCA
    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import LocalOutlierFactor
    from sklearn.preprocessing import RobustScaler, StandardScaler

    data = frame[numeric_columns].dropna().copy()
    if len(data) > 6_000:
        data = data.sample(6_000, random_state=random_state)
    values = data.to_numpy(dtype=float)
    masks: dict[str, np.ndarray] = {}

    q1 = np.nanpercentile(values, 25, axis=0)
    q3 = np.nanpercentile(values, 75, axis=0)
    iqr = q3 - q1
    masks["IQR"] = ((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).any(axis=1)

    z = np.abs((values - np.mean(values, axis=0)) / np.where(np.std(values, axis=0) == 0, 1, np.std(values, axis=0)))
    masks["Z-score |z|>3"] = (z > 3).any(axis=1)

    scaled = RobustScaler().fit_transform(values)
    for contamination in (0.01, 0.05, 0.10):
        model = IsolationForest(contamination=contamination, random_state=random_state, n_estimators=150, n_jobs=-1)
        masks[f"Isolation Forest ({contamination})"] = model.fit_predict(scaled) == -1
    for neighbors in (10, 20, 50):
        model = LocalOutlierFactor(n_neighbors=neighbors, contamination=0.05, n_jobs=-1)
        masks[f"LOF ({neighbors})"] = model.fit_predict(scaled) == -1

    reduced = PCA(n_components=min(5, scaled.shape[1]), random_state=random_state).fit_transform(scaled)
    # eps is stated explicitly and must be interpreted as a tunable DBSCAN choice.
    dbscan_labels = DBSCAN(eps=2.2, min_samples=10, n_jobs=-1).fit_predict(reduced)
    masks["DBSCAN noise"] = dbscan_labels == -1

    summary = pd.DataFrame([
        {"method": name, "outlier_count": int(mask.sum()), "outlier_rate": float(mask.mean())}
        for name, mask in masks.items()
    ]).sort_values("outlier_rate", ascending=False)
    index = list(masks)
    jaccard = pd.DataFrame(index=index, columns=index, dtype=float)
    for a in index:
        for b in index:
            union = np.logical_or(masks[a], masks[b]).sum()
            intersection = np.logical_and(masks[a], masks[b]).sum()
            jaccard.loc[a, b] = float(intersection / union) if union else 1.0
    return data, masks, summary, jaccard


def ks_before_after_outlier_removal(data: pd.DataFrame, outlier_mask: np.ndarray, numeric_columns: list[str]):
    """Descriptive KS comparisons; the samples are nested, not independent."""
    rows = []
    kept = data.loc[~outlier_mask]
    for col in numeric_columns:
        stat, pvalue = ks_2samp(data[col].dropna(), kept[col].dropna())
        rows.append({"feature": col, "KS_statistic": float(stat), "p_value": float(pvalue)})
    return pd.DataFrame(rows)


def binary_target(series: pd.Series) -> pd.Series:
    clean = series.astype("string").str.strip().str.rstrip(".")
    mapping = {"<=50K": 0, ">50K": 1}
    mapped = clean.map(mapping)
    if mapped.isna().any():
        bad = clean[mapped.isna()].unique().tolist()
        raise ValueError(f"Income labels غير معروفة: {bad}")
    return mapped.astype(int)


def make_preprocessor(
    numeric_columns, categorical_columns, numeric_scaler="standard", minmax=False,
    sparse_threshold=0.0,
):
    """Leakage-safe ColumnTransformer for mixed tabular features."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, RobustScaler, StandardScaler

    if minmax:
        scaler = MinMaxScaler()
    elif numeric_scaler == "robust":
        scaler = RobustScaler()
    else:
        scaler = StandardScaler()
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", scaler),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="first")),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns),
    ], remainder="drop", sparse_threshold=sparse_threshold)


def encode_variants(X_train: pd.DataFrame, X_test: pd.DataFrame, categorical_columns: list[str], y_train):
    """Create one-hot, ordinal, target, binary and frequency encodings.

    TargetEncoder.fit_transform performs internal cross-fitting on the training set.
    All mappings are learned from training data only and then applied to test data.
    """
    from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, TargetEncoder

    train_cat = X_train[categorical_columns].fillna("__MISSING__").astype(str)
    test_cat = X_test[categorical_columns].fillna("__MISSING__").astype(str)
    outputs = {}

    onehot = OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=True)
    outputs["One-Hot"] = (onehot.fit_transform(train_cat), onehot.transform(test_cat), onehot.get_feature_names_out(categorical_columns))

    ordinal = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    outputs["Ordinal"] = (ordinal.fit_transform(train_cat), ordinal.transform(test_cat), np.array(categorical_columns))

    target_encoder = TargetEncoder(target_type="binary", smooth="auto", cv=5, shuffle=True, random_state=RANDOM_SEED)
    outputs["Target (cross-fit)"] = (
        target_encoder.fit_transform(train_cat, y_train),
        target_encoder.transform(test_cat),
        np.array(categorical_columns),
    )

    binary_train, binary_test, binary_names = [], [], []
    # Binary encoding is reserved for high-cardinality categorical columns (>20 values).
    high_cardinality = [col for col in categorical_columns if train_cat[col].nunique(dropna=True) > 20]
    for col in high_cardinality:
        categories = pd.Index(train_cat[col].unique())
        lookup = {value: idx for idx, value in enumerate(categories)}
        unknown_code = len(lookup)
        n_bits = max(1, int(np.ceil(np.log2(max(len(categories) + 1, 2)))))
        train_codes = train_cat[col].map(lookup).fillna(unknown_code).astype(int).to_numpy()
        test_codes = test_cat[col].map(lookup).fillna(unknown_code).astype(int).to_numpy()
        for bit in range(n_bits):
            binary_train.append((train_codes >> bit) & 1)
            binary_test.append((test_codes >> bit) & 1)
            binary_names.append(f"{col}_bin_{bit}")
    if binary_train:
        binary_train_matrix = np.column_stack(binary_train)
        binary_test_matrix = np.column_stack(binary_test)
    else:
        binary_train_matrix = np.empty((len(X_train), 0), dtype=np.int8)
        binary_test_matrix = np.empty((len(X_test), 0), dtype=np.int8)
    outputs["Binary"] = (binary_train_matrix, binary_test_matrix, np.array(binary_names))

    frequency_train, frequency_test, frequency_names = [], [], []
    for col in categorical_columns:
        freq = train_cat[col].value_counts(normalize=True)
        frequency_train.append(train_cat[col].map(freq).fillna(0).to_numpy())
        frequency_test.append(test_cat[col].map(freq).fillna(0).to_numpy())
        frequency_names.append(f"{col}_frequency")
    outputs["Frequency"] = (np.column_stack(frequency_train), np.column_stack(frequency_test), np.array(frequency_names))
    return outputs

