"""Smoke and integration test suite for Decision Tree Studio (.web/)."""

from __future__ import annotations

import csv
import io
import re
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

WEB_DIR = Path(__file__).resolve().parent
ROOT_DIR = WEB_DIR.parent
for p in (str(WEB_DIR), str(ROOT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import app as web_app  # noqa: E402
import engine  # noqa: E402
from dataloader import DATA_DIR, load_data  # noqa: E402
from main import build_model  # noqa: E402


def _make_synthetic_multiclass_csv(n_rows: int = 60) -> bytes:
    """Create a deterministic comma-delimited 3-class CSV with categorical, numeric, and NaN values."""
    rng = np.random.default_rng(42)
    regions = np.array(["north", "south", "east"])
    tiers = np.array(["basic", "plus", "pro"])
    rows = []
    for i in range(n_rows):
        cls_idx = i % 3
        score = float(rng.normal(loc=20.0 + cls_idx * 15.0, scale=4.0))
        visits = float(rng.integers(1 + cls_idx * 4, 6 + cls_idx * 5))
        region = str(regions[(cls_idx + int(rng.integers(0, 2))) % 3])
        tier = str(tiers[cls_idx])
        if i % 7 == 0:
            score = np.nan
        if i % 9 == 0:
            region = ""
        rows.append(
            {
                "score": "" if np.isnan(score) else f"{score:.3f}",
                "visits": "" if i % 11 == 0 else int(visits),
                "region": region,
                "tier": tier,
                "label": ["Alpha", "Beta", "Gamma"][cls_idx],
            }
        )
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=["score", "visits", "region", "tier", "label"])
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


class DecisionTreeWebSmokeTests(unittest.TestCase):
    """Verify metric parity, Flask API end-to-end flows, and frontend alignment."""

    def setUp(self) -> None:
        with web_app._STORE_LOCK:
            web_app.STORE.clear()
        self.client = web_app.app.test_client()

    def test_01_metric_parity_with_main_and_dataloader(self) -> None:
        """Verify exact metric parity between engine.train_dataset and main.py/dataloader.py."""
        mat_path = DATA_DIR / "student-mat.csv"
        raw_bytes = mat_path.read_bytes()
        df, delim = engine.parse_csv_bytes(raw_bytes, "student-mat.csv")
        self.assertEqual(delim, ";")

        tree_cfg = {
            "max_depth": 4,
            "min_samples_leaf": 1,
            "ccp_alpha": 0.0,
            "criterion": "gini",
            "class_weight": "balanced",
            "test_size": 0.2,
            "folds": 5,
            "repeats": 1,
        }

        def _run_root_reference(X_ref: pd.DataFrame, y_ref: pd.Series) -> tuple[dict, int, int]:
            X_train, X_test, y_train, y_test = train_test_split(
                X_ref, y_ref, test_size=0.2, stratify=y_ref, random_state=42
            )
            ref_model = build_model(X_train, max_depth=4, min_samples_leaf=1, ccp_alpha=0.0)
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            scoring = {
                "accuracy": "accuracy",
                "precision": make_scorer(precision_score, pos_label=0, zero_division=0),
                "recall": make_scorer(recall_score, pos_label=0, zero_division=0),
                "f1": make_scorer(f1_score, pos_label=0, zero_division=0),
                "specificity": make_scorer(recall_score, pos_label=1, zero_division=0),
            }
            cv_raw = cross_validate(ref_model, X_train, y_train, cv=cv, scoring=scoring)
            ref_model.fit(X_train, y_train)
            y_pred = ref_model.predict(X_test)
            fail_proba = 1.0 - ref_model.predict_proba(X_test)[:, 1]
            y_test_fail = 1 - y_test
            ref_tree = ref_model.named_steps["tree"]
            metrics = {
                "test_accuracy": float(accuracy_score(y_test, y_pred)),
                "test_f1_fail": float(f1_score(y_test, y_pred, pos_label=0, zero_division=0)),
                "test_precision_fail": float(precision_score(y_test, y_pred, pos_label=0, zero_division=0)),
                "test_recall_fail": float(recall_score(y_test, y_pred, pos_label=0, zero_division=0)),
                "test_specificity": float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)),
                "roc_auc": float(roc_auc_score(y_test_fail, fail_proba)),
                "pr_auc": float(average_precision_score(y_test_fail, fail_proba)),
                "cv_accuracy_mean": float(np.mean(cv_raw["test_accuracy"])),
                "cv_f1_mean": float(np.mean(cv_raw["test_f1"])),
            }
            return metrics, int(ref_tree.get_n_leaves()), int(ref_tree.get_depth())

        def _assert_parity(label: str, eng_res: dict, ref_metrics: dict, ref_leaves: int, ref_depth: int) -> None:
            eng_metrics = {
                "test_accuracy": eng_res["test_scores"]["accuracy"],
                "test_f1_fail": eng_res["test_scores"]["f1"],
                "test_precision_fail": eng_res["test_scores"]["precision"],
                "test_recall_fail": eng_res["test_scores"]["recall"],
                "test_specificity": eng_res["test_scores"]["specificity"],
                "roc_auc": eng_res["roc_auc"],
                "pr_auc": eng_res["pr_auc"],
                "cv_accuracy_mean": eng_res["cv_scores"]["accuracy"]["mean"],
                "cv_f1_mean": eng_res["cv_scores"]["f1"]["mean"],
            }
            for key in ref_metrics:
                diff = abs(eng_metrics[key] - ref_metrics[key])
                self.assertLess(
                    diff,
                    1e-9,
                    f"[{label}] Parity mismatch for {key}: engine={eng_metrics[key]} vs ref={ref_metrics[key]} (diff={diff})",
                )
            self.assertEqual(eng_res["tree_diagnostics"]["n_leaves"], ref_leaves)
            self.assertEqual(eng_res["tree_diagnostics"]["actual_depth"], ref_depth)

        # Case A: Raw CSV (30 raw / 56 encoded features) vs load_data("mat") without synthetic "course" column
        cfg_raw = engine.default_config(df)
        cfg_raw["tree_config"] = dict(tree_cfg)
        eng_raw = engine.train_dataset(df, "student-mat.csv", cfg_raw)
        X_mat, y_mat = load_data("mat")
        ref_raw_metrics, ref_raw_leaves, ref_raw_depth = _run_root_reference(X_mat.drop(columns=["course"]), y_mat)
        _assert_parity("raw_csv_56_features", eng_raw, ref_raw_metrics, ref_raw_leaves, ref_raw_depth)

        # Case B: CSV with dataloader's synthetic "course='mat'" column (31 raw / 57 encoded features) vs load_data("mat") directly
        df_with_course = df.copy()
        df_with_course["course"] = "mat"
        cfg_course = engine.default_config(df_with_course)
        cfg_course["tree_config"] = dict(tree_cfg)
        eng_course = engine.train_dataset(df_with_course, "student-mat.csv", cfg_course)
        ref_course_metrics, ref_course_leaves, ref_course_depth = _run_root_reference(X_mat, y_mat)
        _assert_parity("with_course_57_features", eng_course, ref_course_metrics, ref_course_leaves, ref_course_depth)

        # Also verify student-por.csv training and summary CSV export schema
        por_bytes = (DATA_DIR / "student-por.csv").read_bytes()
        por_df, por_delim = engine.parse_csv_bytes(por_bytes, "student-por.csv")
        self.assertEqual(por_delim, ";")
        por_res = engine.train_dataset(por_df, "student-por.csv", engine.default_config(por_df))
        csv_text = engine.export_summary_csv({"name": "student-por.csv", "result": por_res})
        reader = csv.reader(io.StringIO(csv_text))
        rows = list(reader)
        self.assertGreater(len(rows), 5)
        self.assertEqual(rows[0], ["dataset", "evaluation", "metric", "mean", "std"])

    def test_02_flask_api_end_to_end_and_incremental_uploads(self) -> None:
        """Verify HTML/Plotly serving, single upload+train, incremental multi-CSV upload, config patch, train pending, CSV export, and delete."""
        # 1. GET /
        home_resp = self.client.get("/")
        self.assertEqual(home_resp.status_code, 200)
        html = home_resp.get_data(as_text=True)
        for needle in (
            "/static/plotly.min.js",
            "/static/app.js",
            'id="dropzone"',
            'id="comparison-view"',
            'id="individual-view"',
        ):
            self.assertIn(needle, html, f"Missing {needle} in GET / HTML")

        # 2. GET /static/plotly.min.js
        plotly_resp = self.client.get("/static/plotly.min.js")
        try:
            self.assertEqual(plotly_resp.status_code, 200)
            self.assertGreater(len(plotly_resp.data), 1_000_000)
        finally:
            plotly_resp.close()

        # 3. POST /api/upload with student-mat.csv
        mat_bytes = (DATA_DIR / "student-mat.csv").read_bytes()
        up1 = self.client.post(
            "/api/upload",
            data={"files": (io.BytesIO(mat_bytes), "student-mat.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(up1.status_code, 201)
        up1_json = up1.get_json()
        self.assertEqual(up1_json["errors"], [])
        self.assertEqual(len(up1_json["added"]), 1)
        ds1 = up1_json["added"][0]
        ds1_id = ds1["id"]
        self.assertEqual(ds1["schema"]["delimiter"], ";")
        self.assertEqual(ds1["config"]["target_column"], "G3")
        self.assertEqual(ds1["config"]["drop_columns"], ["G1", "G2"])
        self.assertEqual(ds1["status"], "ready")

        # 4. POST /api/train for Dataset 1
        tr1 = self.client.post("/api/train", json={"dataset_ids": [ds1_id]})
        self.assertEqual(tr1.status_code, 200)
        tr1_json = tr1.get_json()
        self.assertEqual(tr1_json["trained_ids"], [ds1_id])
        self.assertEqual(tr1_json["errors"], {})
        self.assertIsNone(tr1_json["comparison"])

        ds1_trained = next(d for d in tr1_json["datasets"] if d["id"] == ds1_id)
        self.assertEqual(ds1_trained["status"], "trained")
        res1 = ds1_trained["result"]
        self.assertIn("<svg", res1["tree_svg"])
        self.assertGreater(len(res1["rules"]), 0)
        self.assertEqual(len(res1["insights"]), 4)
        self.assertIsNotNone(res1["learning_curve"])
        self.assertIn("matrix", res1["confusion_matrix"])
        self.assertGreater(len(res1["feature_importance"]), 0)

        # 5. Incremental upload AFTER training: student-por.csv + synthetic 3-class CSV
        por_bytes = (DATA_DIR / "student-por.csv").read_bytes()
        syn_bytes = _make_synthetic_multiclass_csv(60)
        up2 = self.client.post(
            "/api/upload",
            data={
                "files": [
                    (io.BytesIO(por_bytes), "student-por.csv"),
                    (io.BytesIO(syn_bytes), "synthetic_3class.csv"),
                ]
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(up2.status_code, 201)
        up2_json = up2.get_json()
        self.assertEqual(up2_json["errors"], [])
        self.assertEqual(len(up2_json["added"]), 2)
        self.assertEqual(len(up2_json["datasets"]), 3)

        ds1_after_up2 = next(d for d in up2_json["datasets"] if d["id"] == ds1_id)
        self.assertEqual(ds1_after_up2["status"], "trained")
        self.assertEqual(ds1_after_up2["result"], res1)

        ds2 = next(d for d in up2_json["added"] if d["name"] == "student-por.csv")
        ds3 = next(d for d in up2_json["added"] if d["name"] == "synthetic_3class.csv")
        self.assertEqual(ds2["schema"]["delimiter"], ";")
        self.assertEqual(ds3["schema"]["delimiter"], ",")
        self.assertEqual(ds3["target_info"]["task_type"], "multiclass")
        self.assertEqual(len(ds3["target_info"]["classes"]), 3)

        # 6. PATCH /api/datasets/<ds2_id>/config
        patch_resp = self.client.patch(
            f"/api/datasets/{ds2['id']}/config",
            json={
                "drop_columns": ["G1", "G2", "school"],
                "tree_config": {"max_depth": 3},
            },
        )
        self.assertEqual(patch_resp.status_code, 200)
        patch_json = patch_resp.get_json()
        self.assertEqual(patch_json["dataset"]["config"]["drop_columns"], ["G1", "G2", "school"])
        self.assertEqual(patch_json["dataset"]["config"]["tree_config"]["max_depth"], 3)
        self.assertEqual(patch_json["dataset"]["status"], "ready")

        # 7. POST /api/train with {} (train pending/modified only)
        tr2 = self.client.post("/api/train", json={})
        self.assertEqual(tr2.status_code, 200)
        tr2_json = tr2.get_json()
        self.assertEqual(tr2_json["errors"], {})
        self.assertEqual(set(tr2_json["trained_ids"]), {ds2["id"], ds3["id"]})

        cmp = tr2_json["comparison"]
        self.assertIsNotNone(cmp)
        self.assertEqual(cmp["dataset_count"], 3)
        self.assertEqual(len(cmp["rows"]), 3)
        self.assertEqual(len(cmp["top_features_by_dataset"]), 3)
        self.assertEqual(len(cmp["insights"]), 3)

        ds3_trained = next(d for d in tr2_json["datasets"] if d["id"] == ds3["id"])
        self.assertEqual(ds3_trained["result"]["task_type"], "multiclass")
        self.assertEqual(ds3_trained["result"]["tree_diagnostics"]["actual_depth"] >= 1, True)

        # 8. GET /api/datasets/<ds1_id>/summary.csv
        csv_resp = self.client.get(f"/api/datasets/{ds1_id}/summary.csv")
        self.assertEqual(csv_resp.status_code, 200)
        csv_lines = csv_resp.get_data(as_text=True).splitlines()
        self.assertGreater(len(csv_lines), 5)
        self.assertEqual(csv_lines[0].strip(), "dataset,evaluation,metric,mean,std")

        # 9. DELETE /api/datasets/<ds2_id>
        del_resp = self.client.delete(f"/api/datasets/{ds2['id']}")
        self.assertEqual(del_resp.status_code, 200)
        del_json = del_resp.get_json()
        self.assertEqual(del_json["deleted_id"], ds2["id"])
        self.assertEqual(len(del_json["datasets"]), 2)
        self.assertIsNotNone(del_json["comparison"])
        self.assertEqual(del_json["comparison"]["dataset_count"], 2)
        self.assertEqual(len(del_json["comparison"]["rows"]), 2)

    def test_03_frontend_js_html_css_alignment(self) -> None:
        """Verify app.js DOM IDs exist in index.html and backend statuses map cleanly to styles.css."""
        html = (WEB_DIR / "templates" / "index.html").read_text(encoding="utf-8")
        app_js = (WEB_DIR / "static" / "app.js").read_text(encoding="utf-8")
        styles_css = (WEB_DIR / "static" / "styles.css").read_text(encoding="utf-8")

        # Check ID_LIST in app.js against index.html
        id_block_match = re.search(r"const\s+ID_LIST\s*=\s*\[(.*?)\];", app_js, re.DOTALL)
        self.assertIsNotNone(id_block_match, "Could not locate ID_LIST in app.js")
        js_ids = re.findall(r'"([^"]+)"', id_block_match.group(1))
        self.assertGreater(len(js_ids), 30)
        missing_ids = [dom_id for dom_id in js_ids if f'id="{dom_id}"' not in html]
        self.assertEqual(missing_ids, [], f"IDs referenced in app.js missing from index.html: {missing_ids}")

        # Check statusPillInfo mapping for all app.py statuses: ready, trained, modified, error
        pill_fn_match = re.search(r"function\s+statusPillInfo\s*\(status\)\s*\{(.*?)\n  \}", app_js, re.DOTALL)
        self.assertIsNotNone(pill_fn_match, "Could not locate statusPillInfo in app.js")
        pill_body = pill_fn_match.group(1)

        # Verify app.js maps trained->trained, modified->modified, error->fit-overfit, ready/default->pending
        self.assertIn('cls: "trained"', pill_body)
        self.assertIn('cls: "modified"', pill_body)
        self.assertIn('cls: "fit-overfit"', pill_body)
        self.assertIn('cls: "pending"', pill_body)

        # Verify each mapped CSS class exists in styles.css (and note .status-pill.ready is not needed because ready->pending)
        for css_cls in ("pending", "trained", "modified", "fit-overfit"):
            self.assertIn(f".status-pill.{css_cls}", styles_css, f"Missing .status-pill.{css_cls} in styles.css")
        self.assertNotIn(".status-pill.ready", styles_css)


if __name__ == "__main__":
    unittest.main(verbosity=2)
