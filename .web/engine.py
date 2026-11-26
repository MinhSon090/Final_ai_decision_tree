"""ML engine for CSV parsing, target setup, Decision Tree training, and comparison."""

from __future__ import annotations

import csv
import io
import math
import re
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    KFold,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_validate,
    learning_curve,
    train_test_split,
)
from sklearn.tree import plot_tree

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dataloader import DATA_DIR  # noqa: E402, F401
from main import build_model  # noqa: E402
from result_writer import save_summary  # noqa: E402

_PLOT_LOCK = threading.Lock()
_DELIMS = [",", ";", "\t", "|"]
_COMMON_TARGETS = ("target", "label", "class", "y", "outcome", "survived", "species", "status", "diagnosis", "churn", "default", "pass")
_TONES = [(0.863, 0.902, 0.937), (0.937, 0.902, 0.863), (0.886, 0.910, 0.894)]


def _clean_json(obj: Any) -> Any:
    """Recursively convert numpy/pandas objects to JSON-safe Python primitives."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.ndarray):
        return _clean_json(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    try:
        if pd.isna(obj):
            return None
    except (TypeError, ValueError):
        pass
    return str(obj)


def _detect_delimiter(lines: list[str]) -> str:
    """Detect CSV delimiter with csv.Sniffer and consistent-column-count fallback."""
    sample = "\n".join(lines[:10])
    try:
        d = csv.Sniffer().sniff(sample, delimiters="".join(_DELIMS)).delimiter
        if d in _DELIMS and min((len(r) for r in csv.reader(lines[:10], delimiter=d)), default=0) > 1:
            return d
    except csv.Error:
        pass
    best, best_score = ",", (-1, -1, 0.0)
    for d in _DELIMS:
        cnts = [len(r) for r in csv.reader(lines[:10], delimiter=d)]
        if cnts:
            med = float(np.median(cnts))
            score = (int(len(set(cnts)) == 1 and cnts[0] > 1), int(min(cnts) > 1), med if med > 1 else 0.0)
            if score > best_score:
                best, best_score = d, score
    return best


def parse_csv_bytes(raw_bytes: bytes, filename: str) -> tuple[pd.DataFrame, str]:
    """Decode raw CSV bytes, auto-detect delimiter, and validate >= 10 rows & >= 2 cols."""
    text = next((raw_bytes.decode(enc) for enc in ("utf-8-sig", "latin-1") if _can_decode(raw_bytes, enc)), None)
    if text is None:
        raise ValueError(f"Could not decode '{filename}' as UTF-8 or Latin-1.")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"'{filename}' is empty.")
    delim = _detect_delimiter(lines)
    df = pd.read_csv(io.StringIO(text), sep=delim)
    df.columns = [str(c).strip() for c in df.columns]
    if len(df) < 10:
        raise ValueError(f"'{filename}' has {len(df)} rows; at least 10 rows are required.")
    if len(df.columns) < 2:
        raise ValueError(f"'{filename}' has {len(df.columns)} column(s); at least 2 columns are required.")
    return df, delim


def _can_decode(b: bytes, enc: str) -> bool:
    try:
        b.decode(enc)
        return True
    except UnicodeDecodeError:
        return False


def inspect_dataframe(df: pd.DataFrame, delimiter: str) -> dict:
    """Summarize dimensions, per-column statistics, and 5-row JSON-safe preview."""
    columns = []
    for col in df.columns:
        s = df[col]
        is_num = bool(pd.api.types.is_numeric_dtype(s))
        entry: dict[str, Any] = {
            "name": str(col),
            "dtype": "numeric" if is_num else "categorical",
            "n_unique": int(s.nunique(dropna=True)),
            "missing": int(s.isna().sum()),
            "sample_values": [str(v) for v in s.dropna().drop_duplicates().iloc[:3]],
        }
        if is_num:
            clean = pd.to_numeric(s, errors="coerce").dropna()
            entry.update({
                "min": float(clean.min()) if len(clean) else None,
                "max": float(clean.max()) if len(clean) else None,
                "median": float(clean.median()) if len(clean) else None,
            })
        columns.append(entry)
    return _clean_json({"rows": len(df), "cols": len(df.columns), "delimiter": delimiter, "columns": columns, "preview": df.head(5).to_dict(orient="records")})


def _clean_labels(s: pd.Series) -> pd.Series:
    if pd.api.types.is_float_dtype(s) and len(s):
        arr = s.to_numpy(dtype=float)
        if np.all(np.isfinite(arr)) and np.all(arr == np.floor(arr)):
            return s.astype(int).astype(str)
    return s.astype(str).str.strip()


def default_config(df: pd.DataFrame) -> dict:
    """Infer default target column, binarization, drop columns, and tree config."""
    cols, drops = [str(c) for c in df.columns], []
    if "G3" in cols and pd.api.types.is_numeric_dtype(df["G3"]):
        target, binarize, thr, low, high, focus = "G3", True, 10.0, "Fail", "Pass", "Fail"
        drops = [c for c in ("G1", "G2") if c in cols]
    else:
        lmap = {c.lower(): c for c in cols}
        target = next((lmap[t] for t in _COMMON_TARGETS if t in lmap), cols[-1])
        s = df[target].dropna()
        is_num = bool(pd.api.types.is_numeric_dtype(df[target]))
        thr = round(float(s.median()), 3) if is_num and len(s) else 0.0
        if is_num and s.nunique() > 15:
            binarize, low, high, focus = True, "Below", "At/Above", "Below"
        else:
            binarize, low, high = False, "Low", "High"
            vc = _clean_labels(s).value_counts()
            focus = str(vc.sort_values().index[0]) if len(vc) == 2 else (str(sorted(vc.index)[0]) if len(vc) else "")
    if "Unnamed: 0" in cols and target != "Unnamed: 0" and "Unnamed: 0" not in drops:
        drops.append("Unnamed: 0")
    return {
        "target_column": target, "drop_columns": drops, "binarize": binarize, "threshold": thr,
        "low_label": low, "high_label": high, "focus_class": focus,
        "tree_config": {"max_depth": 4, "min_samples_leaf": 1, "ccp_alpha": 0.0, "criterion": "gini", "class_weight": "balanced", "test_size": 0.2, "folds": 5, "repeats": 1},
    }


def prepare_target_info(df: pd.DataFrame, config: dict) -> tuple[pd.Series, dict]:
    """Build target label Series and class-distribution metadata."""
    col = config["target_column"]
    if col not in df.columns:
        raise ValueError(f"Target column '{col}' not found.")
    raw, can_bin = df[col].dropna(), bool(pd.api.types.is_numeric_dtype(df[col]))
    if config.get("binarize") and can_bin:
        low = str(config.get("low_label") or "Low").strip() or "Low"
        high = str(config.get("high_label") or "High").strip() or "High"
        y_lbl = pd.Series(np.where(pd.to_numeric(raw, errors="coerce") >= float(config.get("threshold", 0.0)), high, low), index=raw.index, dtype="object")
    else:
        y_lbl = _clean_labels(raw)
    vc = y_lbl.value_counts()
    classes = sorted(str(k) for k in vc.index)
    err = None
    if len(classes) < 2:
        err = f"Target '{col}' has {len(classes)} class; at least 2 are required."
    elif len(classes) > 20:
        err = f"Target '{col}' has {len(classes)} unique classes (max 20)." + (" Enable binarization with a threshold." if can_bin else "")
    return y_lbl, _clean_json({"task_type": "binary" if len(classes) == 2 else "multiclass", "classes": classes, "class_counts": {c: int(vc[c]) for c in classes}, "can_binarize": can_bin, "error": err})


def _prepare_features(df: pd.DataFrame, target_col: str, drop_cols: list[str]) -> pd.DataFrame:
    """Drop target/excluded/all-NaN columns and impute numeric and categorical features."""
    X = df.drop(columns=[c for c in {target_col, *(drop_cols or [])} if c in df.columns]).dropna(axis=1, how="all").copy()
    if X.shape[1] < 1:
        raise ValueError("At least 1 feature column must remain after exclusions.")
    for c in X.select_dtypes(include=["number"]).columns:
        med = X[c].median()
        X[c] = X[c].fillna(float(med) if pd.notna(med) else 0.0)
    for c in X.select_dtypes(exclude=["number"]).columns:
        X[c] = X[c].fillna("Missing").astype(str).astype(object)
    return X


def _clean_feature_name(raw_name: str, raw_columns: list[str]) -> str:
    """Strip ColumnTransformer prefixes and format one-hot names as 'col = val'."""
    if raw_name.startswith("numeric__"):
        return raw_name[9:]
    if raw_name.startswith("categorical__"):
        body = raw_name[13:]
        for col in sorted(raw_columns, key=len, reverse=True):
            if body.startswith(f"{col}_"):
                return f"{col} = {body[len(col) + 1:]}"
        return body
    return raw_name


def _render_tree_svg(tree: Any, feature_names: list[str], class_names: list[str]) -> str:
    """Render Decision Tree structure as muted editorial SVG."""
    with _PLOT_LOCK:
        w = min(28.0, max(11.0, max(2, int(tree.get_n_leaves())) * 1.45))
        h = min(18.0, max(5.5, max(1, int(tree.get_depth())) * 1.35 + 2.0))
        fig, ax = plt.subplots(figsize=(w, h))
        plot_tree(tree, feature_names=feature_names, class_names=class_names, filled=True, rounded=True, proportion=True, precision=2, ax=ax, fontsize=9)
        for p in ax.patches:
            r, g, b, _ = p.get_facecolor()
            if min(r, g, b) < 0.97:
                t = _TONES[0] if b >= r and b >= g else (_TONES[1] if r >= g else _TONES[2])
                p.set_facecolor((0.7 * t[0] + 0.3 * r, 0.7 * t[1] + 0.3 * g, 0.7 * t[2] + 0.3 * b, 1.0))
            p.set_edgecolor("#94A3B8")
            p.set_linewidth(0.9)
        buf = io.StringIO()
        fig.savefig(buf, format="svg", bbox_inches="tight", transparent=True)
        plt.close(fig)
    svg = re.sub(r"<\?xml[^>]*\?>\s*", "", buf.getvalue(), count=1)
    return re.sub(r"<!DOCTYPE[^>]*>\s*", "", svg, count=1).strip()


def _extract_rules(tree: Any, feature_names: list[str], class_names: list[str]) -> list[dict]:
    """Extract top 8 decision paths sorted by leaf sample count descending."""
    t, rules = tree.tree_, []

    def walk(node: int, conds: list[str]) -> None:
        left, right = int(t.children_left[node]), int(t.children_right[node])
        if left == right:
            vals = t.value[node][0]
            tot, pred = float(vals.sum()), int(np.argmax(vals))
            rules.append({"conditions": conds, "prediction": class_names[pred], "samples": int(t.n_node_samples[node]), "confidence": float(vals[pred] / tot) if tot > 0 else 0.0})
            return
        fn, thr = feature_names[int(t.feature[node])], float(t.threshold[node])
        if abs(thr - 0.5) < 1e-6 and " = " in fn:
            col, val = fn.split(" = ", 1)
            lc, rc = f"{col} != {val}", f"{col} = {val}"
        else:
            lc, rc = f"{fn} <= {thr:.3g}", f"{fn} > {thr:.3g}"
        walk(left, [*conds, lc])
        walk(right, [*conds, rc])

    walk(0, [])
    return sorted(rules, key=lambda r: r["samples"], reverse=True)[:8]


def _build_insights(is_bin: bool, classes: list[str], ts: dict, auc: float | None, feats: list[dict], diag: dict) -> list[dict]:
    """Build 4 plain-English takeaways from evaluation results."""
    acc_txt = f"The model achieves {ts['accuracy']:.1%} test accuracy across {len(classes)} classes." + (f" ROC-AUC is {auc:.3f}." if auc is not None else "")
    det_txt = (
        f"For '{classes[0]}', recall is {ts['recall']:.1%}, precision is {ts['precision']:.1%}, F1 is {ts['f1']:.3f} (specificity {ts['specificity']:.1%})."
        if is_bin else f"Macro-F1 is {ts['f1']:.3f} (macro precision {ts['precision']:.1%}, macro recall {ts['recall']:.1%})."
    )
    drivers = ", ".join(f"{f['feature']} ({f['importance']:.1%})" for f in feats[:3]) or "None"
    fit_txt = f"Status: {diag['fit_status']} — train F1 {diag['train_f1']:.3f} vs test F1 {diag['test_f1']:.3f} (gap {diag['train_test_f1_gap']:+.3f}), {diag['n_leaves']} leaves at depth {diag['actual_depth']}."
    return [{"title": "Overall Accuracy", "body": acc_txt}, {"title": "Target Detection", "body": det_txt}, {"title": "Top Decision Drivers", "body": f"Most influential split features: {drivers}."}, {"title": "Overfitting Check", "body": fit_txt}]


def _compute_curves(y_arr: np.ndarray, proba: np.ndarray, tree_cls: list[int], classes: list[str], is_bin: bool) -> tuple[float | None, float | None, list[dict], list[dict]]:
    """Compute ROC/PR AUC and curve coordinates for binary or multiclass OVR."""
    rocs, prs, aucs, aps = [], [], [], []
    targets = [0] if is_bin else list(range(len(classes)))
    for idx in targets:
        if idx not in tree_cls:
            continue
        y_bin = (y_arr == idx).astype(int)
        if not (0 < y_bin.sum() < len(y_bin)):
            continue
        p = proba[:, tree_cls.index(idx)]
        auc, ap = float(roc_auc_score(y_bin, p)), float(average_precision_score(y_bin, p))
        fpr, tpr, _ = roc_curve(y_bin, p)
        prec, rec, _ = precision_recall_curve(y_bin, p)
        rocs.append({"label": classes[idx], "fpr": fpr.tolist(), "tpr": tpr.tolist(), "auc": auc})
        prs.append({"label": classes[idx], "recall": rec.tolist(), "precision": prec.tolist(), "ap": ap})
        aucs.append(auc)
        aps.append(ap)
    return (float(np.mean(aucs)) if aucs else None), (float(np.mean(aps)) if aps else None), rocs, prs


def train_dataset(df: pd.DataFrame, name: str, config: dict) -> dict:
    """Train a Decision Tree via main.build_model and compute full diagnostics."""
    y_lbl, tinfo = prepare_target_info(df, config)
    if tinfo.get("error"):
        raise ValueError(tinfo["error"])
    X = _prepare_features(df.loc[y_lbl.index], config["target_column"], config.get("drop_columns", []))
    raw_cols, classes = list(X.columns), list(tinfo["classes"])
    is_bin = len(classes) == 2
    ordered = [config["focus_class"], next(c for c in classes if c != config["focus_class"])] if is_bin and config.get("focus_class") in classes else sorted(classes)
    y = y_lbl.map({lbl: i for i, lbl in enumerate(ordered)}).astype(int)
    tc, warns = config["tree_config"], []

    tsz = float(tc.get("test_size", 0.2))
    try:
        strat = y if int(y.value_counts().min()) >= 2 else None
        if strat is None:
            warns.append("A class has fewer than 2 samples; used unstratified split.")
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=tsz, stratify=strat, random_state=42)
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=tsz, random_state=42)
        warns.append("Stratified split failed for current test size; used unstratified split.")

    raw_depth = tc.get("max_depth")
    model = build_model(X_train, max_depth=None if raw_depth in (None, 0, "", "none") else int(raw_depth), min_samples_leaf=int(tc.get("min_samples_leaf", 1)), ccp_alpha=float(tc.get("ccp_alpha", 0.0)))
    model.set_params(tree__criterion=tc.get("criterion", "gini"), tree__class_weight=None if tc.get("class_weight") in (None, "none", "") else "balanced")

    req_folds, repeats, min_cnt = int(tc.get("folds", 5)), int(tc.get("repeats", 1)), int(y_train.value_counts().min())
    if min_cnt < 2:
        eff_folds, cv, cv_label = 2, KFold(n_splits=2, shuffle=True, random_state=42), "2-fold CV"
        warns.append("Training fold has class count < 2; fell back to 2-fold unstratified CV.")
    else:
        eff_folds = max(2, min(req_folds, min_cnt))
        if eff_folds < req_folds:
            warns.append(f"CV folds capped from {req_folds} to {eff_folds} due to smallest class count.")
        cv = StratifiedKFold(n_splits=eff_folds, shuffle=True, random_state=42) if repeats <= 1 else RepeatedStratifiedKFold(n_splits=eff_folds, n_repeats=repeats, random_state=42)
        cv_label = f"{eff_folds}-fold CV" if repeats <= 1 else f"{repeats}x repeated {eff_folds}-fold CV"

    scoring = (
        {"accuracy": "accuracy", "precision": make_scorer(precision_score, pos_label=0, zero_division=0), "recall": make_scorer(recall_score, pos_label=0, zero_division=0), "f1": make_scorer(f1_score, pos_label=0, zero_division=0), "specificity": make_scorer(recall_score, pos_label=1, zero_division=0)}
        if is_bin else {"accuracy": "accuracy", "precision": make_scorer(precision_score, average="macro", zero_division=0), "recall": make_scorer(recall_score, average="macro", zero_division=0), "f1": make_scorer(f1_score, average="macro", zero_division=0)}
    )
    cv_raw = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring)
    cv_folds = {m: cv_raw[f"test_{m}"].tolist() for m in scoring}
    cv_sum: dict[str, Any] = {m: {"mean": float(np.mean(v)), "std": float(np.std(v))} for m, v in cv_folds.items()}
    if not is_bin:
        cv_sum["specificity"] = None

    model.fit(X_train, y_train)
    y_pred, proba, tree = model.predict(X_test), model.predict_proba(X_test), model.named_steps["tree"]
    test_scores = (
        {"accuracy": float(accuracy_score(y_test, y_pred)), "precision": float(precision_score(y_test, y_pred, pos_label=0, zero_division=0)), "recall": float(recall_score(y_test, y_pred, pos_label=0, zero_division=0)), "f1": float(f1_score(y_test, y_pred, pos_label=0, zero_division=0)), "specificity": float(recall_score(y_test, y_pred, pos_label=1, zero_division=0))}
        if is_bin else {"accuracy": float(accuracy_score(y_test, y_pred)), "precision": float(precision_score(y_test, y_pred, average="macro", zero_division=0)), "recall": float(recall_score(y_test, y_pred, average="macro", zero_division=0)), "f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)), "specificity": None}
    )
    roc_auc, pr_auc, roc_curves, pr_curves = _compute_curves(y_test.to_numpy(), proba, list(tree.classes_), ordered, is_bin)
    rep = classification_report(y_test, y_pred, labels=list(range(len(ordered))), target_names=ordered, output_dict=True, zero_division=0)
    per_class = [{"label": c, "precision": float(rep[c]["precision"]), "recall": float(rep[c]["recall"]), "f1": float(rep[c]["f1-score"]), "support": int(rep[c]["support"])} for c in ordered]

    tr_pred = model.predict(X_train)
    tr_f1 = float(f1_score(y_train, tr_pred, pos_label=0, zero_division=0) if is_bin else f1_score(y_train, tr_pred, average="macro", zero_division=0))
    gap = tr_f1 - test_scores["f1"]
    diag = {"n_leaves": int(tree.get_n_leaves()), "actual_depth": int(tree.get_depth()), "train_f1": tr_f1, "test_f1": test_scores["f1"], "train_test_f1_gap": gap, "fit_status": "Good Fit" if gap <= 0.08 else ("Mild Overfit" if gap <= 0.18 else "Overfitting")}

    clean_fn = [_clean_feature_name(f, raw_cols) for f in model.named_steps["preprocess"].get_feature_names_out()]
    feat_imp = [{"feature": f, "importance": float(v)} for f, v in sorted(zip(clean_fn, tree.feature_importances_), key=lambda x: x[1], reverse=True)[:10]]

    lc_data = None
    try:
        lc_sc = make_scorer(f1_score, pos_label=0, zero_division=0) if is_bin else "f1_macro"
        sizes, tr_sc, val_sc = learning_curve(model, X_train, y_train, cv=cv, scoring=lc_sc, train_sizes=[0.2, 0.4, 0.6, 0.8, 1.0])
        keep = ~np.isnan(tr_sc).all(axis=1) & ~np.isnan(val_sc).all(axis=1)
        if np.any(keep):
            lc_data = {"sizes": sizes[keep].tolist(), "train_mean": np.nanmean(tr_sc[keep], axis=1).tolist(), "train_std": np.nanstd(tr_sc[keep], axis=1).tolist(), "val_mean": np.nanmean(val_sc[keep], axis=1).tolist(), "val_std": np.nanstd(val_sc[keep], axis=1).tolist()}
    except Exception:
        warns.append("Learning curve skipped due to small sample size.")

    return _clean_json({
        "dataset_name": name, "task_type": "binary" if is_bin else "multiclass", "classes": ordered, "focus_class": ordered[0] if is_bin else None,
        "samples_total": len(X), "train_samples": len(X_train), "test_samples": len(X_test), "features_raw": len(raw_cols), "features_encoded": len(clean_fn),
        "cv_label": cv_label, "cv_scores": cv_sum, "cv_fold_scores": cv_folds, "test_scores": test_scores,
        "roc_auc": roc_auc, "pr_auc": pr_auc, "roc_curves": roc_curves, "pr_curves": pr_curves, "per_class": per_class,
        "tree_diagnostics": diag, "confusion_matrix": {"labels": ordered, "matrix": confusion_matrix(y_test, y_pred, labels=list(range(len(ordered)))).tolist()},
        "feature_importance": feat_imp, "learning_curve": lc_data, "tree_svg": _render_tree_svg(tree, clean_fn, ordered),
        "rules": _extract_rules(tree, clean_fn, ordered), "insights": _build_insights(is_bin, ordered, test_scores, roc_auc, feat_imp, diag), "warnings": warns,
    })


def build_comparison(datasets: list[dict]) -> dict | None:
    """Aggregate cross-dataset metrics, curve overlays, top features, and insights."""
    trained = [d for d in datasets if d.get("result") is not None]
    if len(trained) < 2:
        return None
    rows, roc_ov, pr_ov, top_feats = [], [], [], []
    for d in trained:
        r = d["result"]
        ts, cv, diag = r["test_scores"], r["cv_scores"], r["tree_diagnostics"]
        rows.append({
            "id": d["id"], "name": d["name"], "rows": r["samples_total"], "features": r["features_raw"], "task_type": r["task_type"], "focus_class": r.get("focus_class"),
            "cv_accuracy": cv["accuracy"]["mean"], "cv_accuracy_std": cv["accuracy"]["std"], "cv_f1": cv["f1"]["mean"], "cv_f1_std": cv["f1"]["std"],
            "test_accuracy": ts["accuracy"], "test_precision": ts["precision"], "test_recall": ts["recall"], "test_f1": ts["f1"], "test_specificity": ts.get("specificity"),
            "roc_auc": r.get("roc_auc"), "pr_auc": r.get("pr_auc"), "n_leaves": diag["n_leaves"], "actual_depth": diag["actual_depth"], "train_test_f1_gap": diag["train_test_f1_gap"], "fit_status": diag["fit_status"],
        })
        if r.get("roc_curves"):
            roc_ov.append({"id": d["id"], "name": d["name"], **r["roc_curves"][0]})
        if r.get("pr_curves"):
            pr_ov.append({"id": d["id"], "name": d["name"], **r["pr_curves"][0]})
        top_feats.append({"id": d["id"], "name": d["name"], "features": r["feature_importance"][:5]})

    best_acc, best_f1 = max(rows, key=lambda x: x["test_accuracy"]), max(rows, key=lambda x: x["test_f1"])
    roc_cands = [x for x in rows if x["roc_auc"] is not None]
    best_roc = max(roc_cands, key=lambda x: x["roc_auc"]) if roc_cands else None
    best_gap, stable = min(rows, key=lambda x: abs(x["train_test_f1_gap"])), min(rows, key=lambda x: x["cv_f1_std"])
    return _clean_json({
        "dataset_count": len(trained), "rows": rows,
        "best_by_metric": {
            "test_accuracy": {"id": best_acc["id"], "name": best_acc["name"], "value": best_acc["test_accuracy"]},
            "test_f1": {"id": best_f1["id"], "name": best_f1["name"], "value": best_f1["test_f1"]},
            "roc_auc": {"id": best_roc["id"], "name": best_roc["name"], "value": best_roc["roc_auc"]} if best_roc else None,
            "smallest_gap": {"id": best_gap["id"], "name": best_gap["name"], "value": best_gap["train_test_f1_gap"]},
        },
        "roc_overlay": roc_ov, "pr_overlay": pr_ov, "top_features_by_dataset": top_feats,
        "insights": [
            {"title": "Top Performer", "body": f"{best_f1['name']} leads in test F1 ({best_f1['test_f1']:.3f}) and {best_acc['name']} leads in accuracy ({best_acc['test_accuracy']:.1%})."},
            {"title": "Cross-Validation Stability", "body": f"{stable['name']} shows the lowest CV F1 variance (+/- {stable['cv_f1_std']:.3f}, mean {stable['cv_f1']:.3f})."},
            {"title": "Generalization", "body": f"{best_gap['name']} generalizes cleanest with train-test F1 gap {best_gap['train_test_f1_gap']:+.3f} ({best_gap['fit_status']})."},
        ],
    })


def export_summary_csv(dataset: dict) -> str:
    """Export trained dataset metrics to CSV text using result_writer.save_summary."""
    r = dataset.get("result")
    if r is None:
        raise ValueError("Dataset has not been trained yet.")
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(dataset["name"]).stem).strip("_") or "dataset"
    cv_scores = {m: np.asarray(vals, dtype=float) for m, vals in r["cv_fold_scores"].items()}
    test_scores = {k: v for k, v in r["test_scores"].items() if v is not None}
    extra = {
        "test probability": {k: v for k, v in {"roc_auc": r.get("roc_auc"), "pr_auc": r.get("pr_auc")}.items() if v is not None},
        "decision tree": {"n_leaves": r["tree_diagnostics"]["n_leaves"], "max_depth": r["tree_diagnostics"]["actual_depth"], "train_f1": r["tree_diagnostics"]["train_f1"], "test_f1": r["tree_diagnostics"]["test_f1"], "train_test_f1_gap": r["tree_diagnostics"]["train_test_f1_gap"]},
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        return save_summary(stem, cv_scores, test_scores, tmpdir, extra, r["cv_label"]).read_text(encoding="utf-8")
