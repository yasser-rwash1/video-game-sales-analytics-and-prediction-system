"""Member 3 (Supervised ML Engineer): Regression & Classification Models, 5-Fold CV, E06-E07, Diagnostics."""

from __future__ import annotations

import json
import os
import time
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree

from src.config import (
    ALL_INPUT_FEATURES,
    FIGURES_DIR,
    MODELS_DIR,
    PREPROCESSOR_PATH,
    RANDOM_STATE,
    RESULTS_DIR,
    TARGET_CLF,
    TARGET_REG,
    TEST_DATA_PATH,
    TRAIN_DATA_PATH,
)


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute standard regression metrics."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {
        "MAE": round(mae, 4),
        "MSE": round(mse, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
    }


def _classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray
) -> dict[str, float]:
    """Compute Accuracy, Precision, Recall, F1, Specificity, and ROC-AUC."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    return {
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "F1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "Specificity": round(specificity, 4),
        "ROC_AUC": round(float(roc_auc_score(y_true, y_prob)), 4),
    }


def _save_and_measure_size(model: Any, path) -> float:
    """Persist model to disk and return file size in KB."""
    joblib.dump(model, path)
    return round(os.path.getsize(path) / 1024.0, 2)


def run_member3_supervised() -> None:
    """Train, tune (5-fold CV), evaluate on Test set, and generate all supervised deliverables."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(TRAIN_DATA_PATH)
    test_df = pd.read_csv(TEST_DATA_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)

    X_train_raw = train_df[ALL_INPUT_FEATURES]
    X_test_raw = test_df[ALL_INPUT_FEATURES]
    y_reg_train = train_df[TARGET_REG].to_numpy()
    y_reg_test = test_df[TARGET_REG].to_numpy()
    y_clf_train = train_df[TARGET_CLF].to_numpy()
    y_clf_test = test_df[TARGET_CLF].to_numpy()

    # Transform using the pre-fitted Train-only preprocessor (zero leakage)
    X_train = preprocessor.transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)
    feature_names = list(preprocessor.named_steps["column_transformer"].get_feature_names_out())

    cv_reg = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_clf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    comparison_rows: list[dict[str, Any]] = []
    tuned_reg_models: dict[str, Any] = {}
    tuned_clf_models: dict[str, Any] = {}
    best_params_log: dict[str, Any] = {}
    cv_reg_rmse: dict[str, float] = {}
    cv_clf_auc: dict[str, float] = {}

    # =========================================================================
    # PART A: REGRESSION MODELS (Predicting Global_Sales)
    # =========================================================================
    reg_specs = [
        (
            "Linear Regression",
            "linear_regression.pkl",
            LinearRegression(),
            GridSearchCV(
                LinearRegression(),
                param_grid={"fit_intercept": [True, False], "positive": [False, True]},
                cv=cv_reg,
                scoring="neg_root_mean_squared_error",
                n_jobs=-1,
            ),
        ),
        (
            "Decision Tree Regressor",
            "decision_tree_regressor.pkl",
            DecisionTreeRegressor(random_state=RANDOM_STATE),
            GridSearchCV(
                DecisionTreeRegressor(random_state=RANDOM_STATE),
                param_grid={
                    "max_depth": [3, 5, 7, 10, 15, None],
                    "min_samples_split": [2, 10, 25],
                    "min_samples_leaf": [1, 5, 15, 30],
                },
                cv=cv_reg,
                scoring="neg_root_mean_squared_error",
                n_jobs=-1,
            ),
        ),
        (
            "AdaBoost Regressor",
            "adaboost_regressor.pkl",
            AdaBoostRegressor(
                estimator=DecisionTreeRegressor(max_depth=3, random_state=RANDOM_STATE),
                random_state=RANDOM_STATE,
            ),
            RandomizedSearchCV(
                AdaBoostRegressor(random_state=RANDOM_STATE),
                param_distributions={
                    "estimator": [
                        DecisionTreeRegressor(max_depth=2, random_state=RANDOM_STATE),
                        DecisionTreeRegressor(max_depth=3, random_state=RANDOM_STATE),
                        DecisionTreeRegressor(max_depth=4, random_state=RANDOM_STATE),
                    ],
                    "n_estimators": [30, 50, 100, 150],
                    "learning_rate": [0.01, 0.05, 0.1, 0.3, 0.5],
                    "loss": ["linear", "square"],
                },
                n_iter=18,
                cv=cv_reg,
                scoring="neg_root_mean_squared_error",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
    ]

    for name, fname, default_est, search_est in reg_specs:
        print(f"[Regression] Training Default & Tuned {name}...")
        # Default model
        t0 = time.perf_counter()
        default_est.fit(X_train, y_reg_train)
        def_train_time = time.perf_counter() - t0

        t0 = time.perf_counter()
        def_pred = default_est.predict(X_test)
        def_pred_time = time.perf_counter() - t0
        def_size = _save_and_measure_size(default_est, MODELS_DIR / f"default_{fname}")

        comparison_rows.append(
            {
                "Task": "Regression",
                "Model": name,
                "Setting": "Default",
                **_regression_metrics(y_reg_test, def_pred),
                "Accuracy": np.nan,
                "Precision": np.nan,
                "Recall": np.nan,
                "F1": np.nan,
                "Specificity": np.nan,
                "ROC_AUC": np.nan,
                "Train_Time_Sec": round(def_train_time, 4),
                "Predict_Time_Sec": round(def_pred_time, 5),
                "Model_Size_KB": def_size,
            }
        )

        # Tuned model via 5-Fold CV
        t0 = time.perf_counter()
        search_est.fit(X_train, y_reg_train)
        tuned_train_time = time.perf_counter() - t0
        best_est = search_est.best_estimator_

        t0 = time.perf_counter()
        tuned_pred = best_est.predict(X_test)
        tuned_pred_time = time.perf_counter() - t0
        tuned_size = _save_and_measure_size(best_est, MODELS_DIR / fname)

        tuned_reg_models[name] = best_est
        best_params_log[name] = {k: str(v) for k, v in search_est.best_params_.items()}
        cv_rmse = round(float(-search_est.best_score_), 4)
        cv_reg_rmse[name] = cv_rmse

        comparison_rows.append(
            {
                "Task": "Regression",
                "Model": name,
                "Setting": "Tuned (5-Fold CV)",
                "CV_Val_Score": cv_rmse,
                **_regression_metrics(y_reg_test, tuned_pred),
                "Accuracy": np.nan,
                "Precision": np.nan,
                "Recall": np.nan,
                "F1": np.nan,
                "Specificity": np.nan,
                "ROC_AUC": np.nan,
                "Train_Time_Sec": round(tuned_train_time, 4),
                "Predict_Time_Sec": round(tuned_pred_time, 5),
                "Model_Size_KB": tuned_size,
            }
        )

    # Select best regressor strictly by 5-Fold CV validation RMSE (NOT test results)
    best_reg_name = min(cv_reg_rmse, key=cv_reg_rmse.get)
    joblib.dump(tuned_reg_models[best_reg_name], MODELS_DIR / "best_regressor.pkl")
    print(f"Best Regressor selected via 5-Fold CV RMSE: {best_reg_name} ({cv_reg_rmse[best_reg_name]})")

    # =========================================================================
    # PART B: CLASSIFICATION MODELS (Predicting Is_Hit)
    # =========================================================================
    clf_specs = [
        (
            "Logistic Regression",
            "logistic_regression.pkl",
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            GridSearchCV(
                LogisticRegression(max_iter=1500, random_state=RANDOM_STATE),
                param_grid={
                    "C": [0.01, 0.1, 1.0, 5.0, 10.0],
                    "class_weight": [None, "balanced"],
                },
                cv=cv_clf,
                scoring="roc_auc",
                n_jobs=-1,
            ),
        ),
        (
            "Decision Tree Classifier",
            "decision_tree_classifier.pkl",
            DecisionTreeClassifier(random_state=RANDOM_STATE),
            GridSearchCV(
                DecisionTreeClassifier(random_state=RANDOM_STATE),
                param_grid={
                    "max_depth": [3, 5, 7, 10, 15, None],
                    "min_samples_split": [2, 10, 25],
                    "min_samples_leaf": [1, 5, 15, 30],
                    "class_weight": [None, "balanced"],
                },
                cv=cv_clf,
                scoring="roc_auc",
                n_jobs=-1,
            ),
        ),
        (
            "AdaBoost Classifier",
            "adaboost_classifier.pkl",
            AdaBoostClassifier(random_state=RANDOM_STATE),
            RandomizedSearchCV(
                AdaBoostClassifier(random_state=RANDOM_STATE),
                param_distributions={
                    "estimator": [
                        DecisionTreeClassifier(max_depth=1, random_state=RANDOM_STATE),
                        DecisionTreeClassifier(max_depth=2, random_state=RANDOM_STATE),
                        DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE),
                    ],
                    "n_estimators": [50, 100, 150, 200],
                    "learning_rate": [0.05, 0.1, 0.3, 0.5, 1.0],
                },
                n_iter=18,
                cv=cv_clf,
                scoring="roc_auc",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
    ]

    for name, fname, default_est, search_est in clf_specs:
        print(f"[Classification] Training Default & Tuned {name}...")
        t0 = time.perf_counter()
        default_est.fit(X_train, y_clf_train)
        def_train_time = time.perf_counter() - t0

        t0 = time.perf_counter()
        def_pred = default_est.predict(X_test)
        def_prob = default_est.predict_proba(X_test)[:, 1]
        def_pred_time = time.perf_counter() - t0
        def_size = _save_and_measure_size(default_est, MODELS_DIR / f"default_{fname}")

        comparison_rows.append(
            {
                "Task": "Classification",
                "Model": name,
                "Setting": "Default",
                "MAE": np.nan,
                "MSE": np.nan,
                "RMSE": np.nan,
                "R2": np.nan,
                **_classification_metrics(y_clf_test, def_pred, def_prob),
                "Train_Time_Sec": round(def_train_time, 4),
                "Predict_Time_Sec": round(def_pred_time, 5),
                "Model_Size_KB": def_size,
            }
        )

        t0 = time.perf_counter()
        search_est.fit(X_train, y_clf_train)
        tuned_train_time = time.perf_counter() - t0
        best_est = search_est.best_estimator_

        t0 = time.perf_counter()
        tuned_pred = best_est.predict(X_test)
        tuned_prob = best_est.predict_proba(X_test)[:, 1]
        tuned_pred_time = time.perf_counter() - t0
        tuned_size = _save_and_measure_size(best_est, MODELS_DIR / fname)

        tuned_clf_models[name] = best_est
        best_params_log[name] = {k: str(v) for k, v in search_est.best_params_.items()}
        cv_auc = round(float(search_est.best_score_), 4)
        cv_clf_auc[name] = cv_auc

        comparison_rows.append(
            {
                "Task": "Classification",
                "Model": name,
                "Setting": "Tuned (5-Fold CV)",
                "CV_Val_Score": cv_auc,
                "MAE": np.nan,
                "MSE": np.nan,
                "RMSE": np.nan,
                "R2": np.nan,
                **_classification_metrics(y_clf_test, tuned_pred, tuned_prob),
                "Train_Time_Sec": round(tuned_train_time, 4),
                "Predict_Time_Sec": round(tuned_pred_time, 5),
                "Model_Size_KB": tuned_size,
            }
        )

    # Select best classifier strictly by 5-Fold CV validation ROC-AUC (NOT test results)
    best_clf_name = max(cv_clf_auc, key=cv_clf_auc.get)
    joblib.dump(tuned_clf_models[best_clf_name], MODELS_DIR / "best_classifier.pkl")
    print(f"Best Classifier selected via 5-Fold CV ROC-AUC: {best_clf_name} ({cv_clf_auc[best_clf_name]})")

    # Save full comparison table
    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(RESULTS_DIR / "supervised_comparison.csv", index=False)

    # Build E06 (Default vs Tuned) & E07 (Decision Tree vs AdaBoost) summary table
    e06_rows = []
    for _, row in comparison_df.iterrows():
        e06_rows.append({"Experiment": "E06 (Default vs Tuned)", **row.to_dict()})

    e07_subset = comparison_df[
        (comparison_df["Setting"] == "Tuned (5-Fold CV)")
        & (comparison_df["Model"].str.contains("Decision Tree|AdaBoost"))
    ].copy()
    e07_subset.insert(0, "Experiment", "E07 (Decision Tree vs AdaBoost)")
    e07_rows = e07_subset.to_dict("records")

    pd.DataFrame(e06_rows + e07_rows).to_csv(RESULTS_DIR / "supervised_experiments.csv", index=False)

    # =========================================================================
    # DIAGNOSTIC STUDIES & FIGURES (Required by Member 3)
    # =========================================================================
    sns.set_theme(style="whitegrid")

    # 1. Linear Regression: Predicted vs Actual & Residuals
    lr_model = tuned_reg_models["Linear Regression"]
    lr_pred = lr_model.predict(X_test)
    residuals = y_reg_test - lr_pred

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].scatter(y_reg_test, lr_pred, alpha=0.45, color="#2563EB", edgecolors="none")
    max_val = max(float(y_reg_test.max()), float(lr_pred.max()), 15.0)
    axes[0].plot([0, 20], [0, 20], "r--", linewidth=1.5, label="Ideal y = x")
    axes[0].set_xlim(0, 18)
    axes[0].set_ylim(-2, 12)
    axes[0].set_title("Linear Regression: Predicted vs Actual Global Sales")
    axes[0].set_xlabel("Actual Global Sales (M)")
    axes[0].set_ylabel("Predicted Global Sales (M)")
    axes[0].legend()

    axes[1].scatter(lr_pred, residuals, alpha=0.45, color="#F59E0B", edgecolors="none")
    axes[1].axhline(0, color="red", linestyle="--", linewidth=1.5)
    axes[1].set_xlim(-2, 10)
    axes[1].set_ylim(-10, 25)
    axes[1].set_title("Linear Regression: Residuals vs Predicted")
    axes[1].set_xlabel("Predicted Global Sales (M)")
    axes[1].set_ylabel("Residual (Actual - Predicted)")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "reg_linear_predicted_residuals.png", dpi=180)
    plt.close(fig)

    # 2. Decision Tree Regressor: Tree Visualization + Depth/Overfitting Study
    depths = [2, 3, 4, 5, 6, 8, 10, 14, 20]
    train_r2s, test_r2s, train_rmses, test_rmses = [], [], [], []
    for d in depths:
        dt_tmp = DecisionTreeRegressor(max_depth=d, min_samples_leaf=5, random_state=RANDOM_STATE)
        dt_tmp.fit(X_train, y_reg_train)
        p_tr = dt_tmp.predict(X_train)
        p_te = dt_tmp.predict(X_test)
        train_r2s.append(float(r2_score(y_reg_train, p_tr)))
        test_r2s.append(float(r2_score(y_reg_test, p_te)))
        train_rmses.append(float(np.sqrt(mean_squared_error(y_reg_train, p_tr))))
        test_rmses.append(float(np.sqrt(mean_squared_error(y_reg_test, p_te))))

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    viz_tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=20, random_state=RANDOM_STATE).fit(X_train, y_reg_train)
    plot_tree(
        viz_tree,
        feature_names=feature_names,
        filled=True,
        rounded=True,
        fontsize=7,
        max_depth=3,
        ax=axes[0],
    )
    axes[0].set_title("Decision Tree Regressor Visualization (max_depth=3 for readability)")

    axes[1].plot(depths, train_r2s, "o-", label="Train R2", color="#2563EB")
    axes[1].plot(depths, test_r2s, "s-", label="Test R2", color="#10B981")
    axes[1].set_title("Decision Tree Depth vs Overfitting (Train vs Test R2)")
    axes[1].set_xlabel("max_depth")
    axes[1].set_ylabel("R2 Score")
    axes[1].legend()
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "reg_decision_tree_viz_and_depth.png", dpi=180)
    plt.close(fig)

    # 3. AdaBoost Regressor: Effect of n_estimators & learning_rate
    n_ests = [25, 50, 100, 150]
    lrs = [0.01, 0.05, 0.1, 0.3]
    heatmap_rmse = np.zeros((len(lrs), len(n_ests)))
    for i, lr in enumerate(lrs):
        for j, ne in enumerate(n_ests):
            ab = AdaBoostRegressor(
                estimator=DecisionTreeRegressor(max_depth=3, random_state=RANDOM_STATE),
                n_estimators=ne,
                learning_rate=lr,
                random_state=RANDOM_STATE,
            )
            ab.fit(X_train, y_reg_train)
            pred_ab = ab.predict(X_test)
            heatmap_rmse[i, j] = float(np.sqrt(mean_squared_error(y_reg_test, pred_ab)))

    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.heatmap(
        heatmap_rmse,
        annot=True,
        fmt=".4f",
        cmap="YlGnBu_r",
        xticklabels=n_ests,
        yticklabels=lrs,
        ax=ax,
    )
    ax.set_title("AdaBoost Regressor Test RMSE: n_estimators vs learning_rate")
    ax.set_xlabel("n_estimators")
    ax.set_ylabel("learning_rate")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "reg_adaboost_hyperparams.png", dpi=180)
    plt.close(fig)

    # 4. Logistic Regression: Confusion Matrix, ROC Curve, and Decision Threshold Impact
    logreg_model = tuned_clf_models["Logistic Regression"]
    logreg_prob = logreg_model.predict_proba(X_test)[:, 1]
    logreg_pred = logreg_model.predict(X_test)
    cm = confusion_matrix(y_clf_test, logreg_pred)
    fpr, tpr, _ = roc_curve(y_clf_test, logreg_prob)

    thresholds = np.linspace(0.1, 0.9, 17)
    thr_prec, thr_rec, thr_f1, thr_spec = [], [], [], []
    for t in thresholds:
        p_t = (logreg_prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_clf_test, p_t).ravel()
        thr_prec.append(float(precision_score(y_clf_test, p_t, zero_division=0)))
        thr_rec.append(float(recall_score(y_clf_test, p_t, zero_division=0)))
        thr_f1.append(float(f1_score(y_clf_test, p_t, zero_division=0)))
        thr_spec.append(float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0], cbar=False)
    axes[0].set_title("Logistic Regression Confusion Matrix (t=0.5)")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    axes[1].plot(fpr, tpr, color="#2563EB", lw=2, label=f"AUC = {roc_auc_score(y_clf_test, logreg_prob):.3f}")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1)
    axes[1].set_title("Logistic Regression ROC Curve")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend()

    axes[2].plot(thresholds, thr_prec, label="Precision", marker="o", markersize=4)
    axes[2].plot(thresholds, thr_rec, label="Recall", marker="s", markersize=4)
    axes[2].plot(thresholds, thr_f1, label="F1-Score", marker="^", markersize=4)
    axes[2].plot(thresholds, thr_spec, label="Specificity", linestyle="--")
    axes[2].set_title("Decision Threshold Impact (Logistic Regression)")
    axes[2].set_xlabel("Probability Threshold")
    axes[2].set_ylabel("Metric Score")
    axes[2].legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "clf_logreg_cm_roc_threshold.png", dpi=180)
    plt.close(fig)

    # 5. All Tuned Classifiers ROC Comparison
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    for clf_name, clf_est in tuned_clf_models.items():
        probs = clf_est.predict_proba(X_test)[:, 1]
        c_fpr, c_tpr, _ = roc_curve(y_clf_test, probs)
        c_auc = roc_auc_score(y_clf_test, probs)
        ax.plot(c_fpr, c_tpr, lw=2.2, label=f"{clf_name} (AUC = {c_auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_title("Classification Models ROC Curve Comparison (Test Set)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "clf_models_roc_comparison.png", dpi=180)
    plt.close(fig)

    # Save structured diagnostic notes for Technical Report & Streamlit
    notes = {
        "best_regressor": best_reg_name,
        "best_classifier": best_clf_name,
        "best_hyperparameters": best_params_log,
        "ols_explanation": (
            "Ordinary Least Squares (OLS) in Linear Regression finds weights w that minimize "
            "the Sum of Squared Residuals: sum((y_i - y_hat_i)^2). Because squaring penalizes large "
            "errors heavily, blockbuster outliers (like Wii Sports at 82.53M) pull linear predictions "
            "and inflate RMSE compared to MAE."
        ),
        "depth_study": [
            {
                "max_depth": d,
                "train_r2": round(tr, 4),
                "test_r2": round(te, 4),
                "train_rmse": round(tr_e, 4),
                "test_rmse": round(te_e, 4),
            }
            for d, tr, te, tr_e, te_e in zip(depths, train_r2s, test_r2s, train_rmses, test_rmses)
        ],
        "adaboost_grid": {
            "n_estimators": n_ests,
            "learning_rates": lrs,
            "test_rmse_matrix": np.round(heatmap_rmse, 4).tolist(),
        },
        "threshold_analysis": [
            {
                "threshold": round(float(t), 2),
                "precision": round(p, 4),
                "recall": round(r, 4),
                "f1": round(f1, 4),
                "specificity": round(sp, 4),
            }
            for t, p, r, f1, sp in zip(thresholds, thr_prec, thr_rec, thr_f1, thr_spec)
        ],
    }
    with open(RESULTS_DIR / "supervised_notes.json", "w", encoding="utf-8") as f:
        json.dump(notes, f, indent=2)

    print("Member 3 supervised modeling completed successfully!")


if __name__ == "__main__":
    run_member3_supervised()
