"""Routes and REST API endpoints for the Video Game Sales Flask web application."""

from __future__ import annotations

import io
import json
from typing import Any

import numpy as np
import pandas as pd
import plotly
import plotly.express as px
import plotly.graph_objects as go
from flask import (
    Blueprint,
    Response,
    current_app,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    url_for,
)

import eda_plots
from src.config import (
    ALL_INPUT_FEATURES,
    DATA_DIR,
    DEMO_DATA_PATH,
    FIGURES_DIR,
    HIT_THRESHOLD,
    REFERENCE_YEAR,
)

bp = Blueprint("main", __name__)


def _store() -> dict[str, Any]:
    return current_app.config["STORE"]


def _fig_to_json(fig: go.Figure) -> str:
    return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)


def _predict_dataframe(
    input_df: pd.DataFrame,
    store: dict[str, Any],
    reg_choice: str = "Best (5-Fold CV Selected)",
    clf_choice: str = "Best (5-Fold CV Selected)",
    threshold: float = HIT_THRESHOLD,
) -> pd.DataFrame:
    """Run leakage-free preprocessing, regression, classification, and clustering."""
    reg_key = reg_choice if reg_choice in store["reg_models"] else "Best (5-Fold CV Selected)"
    clf_key = clf_choice if clf_choice in store["clf_models"] else "Best (5-Fold CV Selected)"

    X_trans = store["preprocessor"].transform(input_df)
    sales_pred = np.clip(store["reg_models"][reg_key].predict(X_trans), 0.0, None)
    hit_prob = store["clf_models"][clf_key].predict_proba(X_trans)[:, 1]
    hit_pred = (hit_prob >= threshold).astype(int)

    X_clust = store["clustering_scaler"].transform(input_df)
    cluster_ids = store["kmeans"].predict(X_clust)
    pca_coords = store["clustering_pca"].transform(X_clust)
    cluster_map = store["clustering_meta"]["cluster_labels"]

    sanitizer = store["preprocessor"].named_steps["sanitizer"]
    clean_df = sanitizer.transform(input_df)
    year_num = pd.to_numeric(clean_df["Year_of_Release"], errors="coerce").fillna(2010)
    critic_num = pd.to_numeric(clean_df["Critic_Score"], errors="coerce").fillna(71.0)
    user_num = pd.to_numeric(clean_df["User_Score"], errors="coerce").fillna(7.5)

    out = input_df.copy()
    out["Game_Age"] = REFERENCE_YEAR - year_num
    out["Score_Diff"] = critic_num - (user_num * 10.0)
    out["Predicted_Global_Sales_M"] = np.round(sales_pred, 4)
    out["Hit_Probability"] = np.round(hit_prob, 4)
    out["Predicted_Is_Hit"] = hit_pred
    out["Hit_Label"] = np.where(hit_pred == 1, "HIT (>= 0.5M)", "NON-HIT (< 0.5M)")
    out["Cluster_ID"] = cluster_ids
    out["Cluster_Name"] = [cluster_map[int(c)]["name"] for c in cluster_ids]
    out["Cluster_Description"] = [cluster_map[int(c)]["description"] for c in cluster_ids]
    out["PCA_1"] = np.round(pca_coords[:, 0], 4)
    out["PCA_2"] = np.round(pca_coords[:, 1], 4)
    return out


def _build_pca_figure(store: dict[str, Any], new_pca: list[float] | None = None) -> str:
    """Create 2D PCA cluster space chart with centroids and optional new game point."""
    centers_pca = store["clustering_pca"].transform(store["kmeans"].cluster_centers_)
    cluster_map = store["clustering_meta"]["cluster_labels"]

    fig = go.Figure()
    for cid, info in cluster_map.items():
        fig.add_trace(
            go.Scatter(
                x=[float(centers_pca[cid, 0])],
                y=[float(centers_pca[cid, 1])],
                mode="markers+text",
                marker=dict(size=16, symbol="diamond"),
                text=[f"C{cid}: {info['name']}"],
                textposition="top center",
                name=f"Cluster {cid}",
            )
        )
    if new_pca is not None:
        fig.add_trace(
            go.Scatter(
                x=[float(new_pca[0])],
                y=[float(new_pca[1])],
                mode="markers+text",
                marker=dict(size=18, color="#dc2626", symbol="star"),
                text=["Your Game"],
                textposition="bottom center",
                name="Input Game",
            )
        )
    fig.update_layout(
        title="2D PCA Cluster Space & Centroids",
        xaxis_title="PCA Component 1",
        yaxis_title="PCA Component 2",
        template="plotly_white",
        height=390,
        margin=dict(l=40, r=20, t=50, b=40),
    )
    return _fig_to_json(fig)


@bp.route("/")
def index():
    return redirect(url_for("main.home"))


@bp.route("/home")
def home():
    store = _store()
    sup_comp = store["sup_comp"]
    best_reg_name = store["sup_notes"]["best_regressor"]
    best_clf_name = store["sup_notes"]["best_classifier"]

    reg_row = sup_comp[(sup_comp["Task"] == "Regression") & (sup_comp["Setting"] == "Tuned (5-Fold CV)")].sort_values("RMSE").iloc[0]
    clf_row = sup_comp[(sup_comp["Task"] == "Classification") & (sup_comp["Setting"] == "Tuned (5-Fold CV)")].sort_values("ROC_AUC", ascending=False).iloc[0]

    return render_template(
        "home.html",
        active="home",
        audit=store["audit"],
        best_reg_name=best_reg_name,
        best_clf_name=best_clf_name,
        reg_row=reg_row.to_dict(),
        clf_row=clf_row.to_dict(),
    )


@bp.route("/dataset")
def dataset():
    store = _store()
    eda_df = store["eda_df"]
    charts = [
        ("1. Global Sales Evolution Over Years (Line)", _fig_to_json(eda_plots.plot_sales_over_years(eda_df))),
        ("2. Top Genres Sales Over Time (Area)", _fig_to_json(eda_plots.plot_top_genres_area(eda_df))),
        ("3. Sales & Critic Score Distributions (Histogram)", _fig_to_json(eda_plots.plot_distributions_histogram(eda_df))),
        ("4. Top 10 Platforms (Bar)", _fig_to_json(eda_plots.plot_top_platforms_or_publishers_bar(eda_df))),
        ("5. Global Sales Share by Genre (Pie)", _fig_to_json(eda_plots.plot_market_share_pie(eda_df))),
        ("6. Critic Score by Genre (Box)", _fig_to_json(eda_plots.plot_genre_boxplot(eda_df))),
        ("7. Critic Score vs Global Sales (Scatter)", _fig_to_json(eda_plots.plot_critic_vs_sales_scatter(eda_df))),
        ("8. Critic vs User Score by Hit & Sales (Bubble)", _fig_to_json(eda_plots.plot_critic_vs_user_bubble(eda_df))),
    ]
    return render_template(
        "dataset.html",
        active="dataset",
        audit=store["audit"],
        eda_text=store["eda_text"],
        charts=charts,
    )


@bp.route("/predict", methods=["GET", "POST"])
def predict():
    store = _store()
    eda_df = store["eda_df"]
    options = {
        "platforms": sorted(eda_df["Platform"].dropna().unique().tolist()),
        "genres": sorted(eda_df["Genre"].dropna().unique().tolist()),
        "publishers": sorted(eda_df["Publisher"].dropna().unique().tolist()),
        "developers": sorted(eda_df["Developer"].dropna().unique().tolist()),
        "ratings": sorted(eda_df["Rating"].dropna().unique().tolist()),
        "reg_models": list(store["reg_models"].keys()),
        "clf_models": list(store["clf_models"].keys()),
    }

    form_data = {
        "Platform": "PS4" if "PS4" in options["platforms"] else options["platforms"][0],
        "Year_of_Release": 2016,
        "Genre": "Action" if "Action" in options["genres"] else options["genres"][0],
        "Publisher": "Nintendo" if "Nintendo" in options["publishers"] else options["publishers"][0],
        "Developer": "Nintendo" if "Nintendo" in options["developers"] else options["developers"][0],
        "Rating": "M" if "M" in options["ratings"] else options["ratings"][0],
        "Critic_Score": 86.0,
        "Critic_Count": 55,
        "User_Score": 8.4,
        "User_Count": 1200,
        "reg_choice": "Best (5-Fold CV Selected)",
        "clf_choice": "Best (5-Fold CV Selected)",
        "threshold": 0.50,
    }

    result = None
    pca_json = None
    if request.method == "POST":
        form_data["Platform"] = request.form.get("Platform", form_data["Platform"])
        form_data["Year_of_Release"] = float(request.form.get("Year_of_Release", 2016))
        form_data["Genre"] = request.form.get("Genre", form_data["Genre"])
        form_data["Publisher"] = request.form.get("Publisher", form_data["Publisher"])
        form_data["Developer"] = request.form.get("Developer", form_data["Developer"])
        form_data["Rating"] = request.form.get("Rating", form_data["Rating"])
        form_data["Critic_Score"] = float(request.form.get("Critic_Score", 80))
        form_data["Critic_Count"] = float(request.form.get("Critic_Count", 30))
        form_data["User_Score"] = float(request.form.get("User_Score", 8.0))
        form_data["User_Count"] = float(request.form.get("User_Count", 500))
        form_data["reg_choice"] = request.form.get("reg_choice", form_data["reg_choice"])
        form_data["clf_choice"] = request.form.get("clf_choice", form_data["clf_choice"])
        form_data["threshold"] = float(request.form.get("threshold", 0.50))

        single_df = pd.DataFrame([{k: form_data[k] for k in ALL_INPUT_FEATURES}])
        pred_row = _predict_dataframe(
            single_df,
            store,
            reg_choice=form_data["reg_choice"],
            clf_choice=form_data["clf_choice"],
            threshold=form_data["threshold"],
        ).iloc[0]
        result = pred_row.to_dict()
        pca_json = _build_pca_figure(store, [result["PCA_1"], result["PCA_2"]])

    return render_template(
        "predict.html",
        active="predict",
        options=options,
        form_data=form_data,
        result=result,
        pca_json=pca_json,
    )


@bp.route("/batch", methods=["GET", "POST"])
def batch():
    store = _store()
    reg_models = list(store["reg_models"].keys())
    clf_models = list(store["clf_models"].keys())
    reg_choice = request.form.get("reg_choice", "Best (5-Fold CV Selected)")
    clf_choice = request.form.get("clf_choice", "Best (5-Fold CV Selected)")
    threshold = float(request.form.get("threshold", 0.50))

    results_rows = None
    columns = None
    summary = None
    error_msg = None
    csv_payload = None

    if request.method == "POST":
        action = request.form.get("action", "upload")
        try:
            if action == "demo":
                raw_df = pd.read_csv(DEMO_DATA_PATH)
            else:
                file = request.files.get("csv_file")
                if not file or not file.filename:
                    raise ValueError("Please select a CSV file or click 'Run Sample Demo CSV'.")
                raw_df = pd.read_csv(file)

            if raw_df.empty:
                raise ValueError("The uploaded CSV has 0 rows.")

            pred_df = _predict_dataframe(raw_df, store, reg_choice=reg_choice, clf_choice=clf_choice, threshold=threshold)
            display_cols = [c for c in ["Name", "Platform", "Year_of_Release", "Genre", "Critic_Score", "User_Score", "Predicted_Global_Sales_M", "Hit_Probability", "Hit_Label", "Cluster_Name"] if c in pred_df.columns]
            columns = display_cols
            results_rows = pred_df[display_cols].fillna("—").to_dict(orient="records")
            summary = {
                "total": len(pred_df),
                "hits": int((pred_df["Predicted_Is_Hit"] == 1).sum()),
                "avg_sales": round(float(pred_df["Predicted_Global_Sales_M"].mean()), 2),
                "total_sales": round(float(pred_df["Predicted_Global_Sales_M"].sum()), 2),
            }
            csv_payload = pred_df.to_csv(index=False)
        except Exception as exc:
            error_msg = str(exc)

    return render_template(
        "batch.html",
        active="batch",
        reg_models=reg_models,
        clf_models=clf_models,
        reg_choice=reg_choice,
        clf_choice=clf_choice,
        threshold=threshold,
        results_rows=results_rows,
        columns=columns,
        summary=summary,
        error_msg=error_msg,
        csv_payload=csv_payload,
    )


@bp.route("/batch/download", methods=["POST"])
def batch_download():
    csv_text = request.form.get("csv_payload", "")
    return Response(
        csv_text,
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=video_game_predictions.csv"},
    )


@bp.route("/models")
def models():
    store = _store()
    sup_comp = store["sup_comp"].fillna("—")
    reg_rows = sup_comp[sup_comp["Task"] == "Regression"].to_dict(orient="records")
    clf_rows = sup_comp[sup_comp["Task"] == "Classification"].to_dict(orient="records")
    best_reg_row = sup_comp[(sup_comp["Task"] == "Regression") & (sup_comp["Setting"] == "Tuned (5-Fold CV)")].sort_values("RMSE").iloc[0].to_dict()
    best_clf_row = sup_comp[(sup_comp["Task"] == "Classification") & (sup_comp["Setting"] == "Tuned (5-Fold CV)")].sort_values("ROC_AUC", ascending=False).iloc[0].to_dict()

    diag_figs = [
        ("Linear Regression: Predicted vs Actual & Residuals", "reg_linear_predicted_residuals.png"),
        ("Decision Tree: Visualization & Depth Study", "reg_decision_tree_viz_and_depth.png"),
        ("AdaBoost Regressor: Hyperparameter Study", "reg_adaboost_hyperparams.png"),
        ("Logistic Regression: Confusion Matrix, ROC & Threshold", "clf_logreg_cm_roc_threshold.png"),
        ("Classification Models ROC Comparison", "clf_models_roc_comparison.png"),
        ("Clustering: Elbow Method & Silhouette Score", "clustering_elbow_silhouette.png"),
        ("Hierarchical Dendrogram & Linkage Comparison (E09)", "clustering_dendrogram_linkage.png"),
        ("2D PCA Cluster Projection", "clustering_pca_2d.png"),
    ]
    available_figs = [(t, fn) for t, fn in diag_figs if (FIGURES_DIR / fn).exists()]

    return render_template(
        "models.html",
        active="models",
        reg_rows=reg_rows,
        clf_rows=clf_rows,
        best_reg_row=best_reg_row,
        best_clf_row=best_clf_row,
        best_reg_name=store["sup_notes"]["best_regressor"],
        best_clf_name=store["sup_notes"]["best_classifier"],
        hyperparams=store["sup_notes"]["best_hyperparameters"],
        available_figs=available_figs,
    )


@bp.route("/experiments")
def experiments():
    store = _store()
    prep_df = store["prep_exp"]
    sup_exp = store["sup_exp"]
    clust_comp = store["clust_comp"].fillna("—")
    clust_prof = store["clust_prof"]

    fig_prep = px.bar(
        prep_df,
        x="Variant",
        y="LogReg_ROC_AUC",
        color="Topic",
        title="Preprocessing Experiments (E01-E05): Logistic Regression ROC-AUC",
        template="plotly_white",
    )
    fig_prep.update_layout(height=360, xaxis_tickangle=-25)

    clf_e67 = sup_exp[sup_exp["Task"] == "Classification"]
    fig_sup = px.bar(
        clf_e67,
        x="Model",
        y="ROC_AUC",
        color="Setting",
        barmode="group",
        hover_data=["Experiment"],
        title="Supervised Experiments (E06-E07): Classification ROC-AUC",
        template="plotly_white",
    )
    fig_sup.update_layout(height=360, xaxis_tickangle=-20)

    return render_template(
        "experiments.html",
        active="experiments",
        prep_rows=prep_df.to_dict(orient="records"),
        sup_rows=sup_exp.fillna("—").to_dict(orient="records"),
        clust_rows=clust_comp.to_dict(orient="records"),
        prof_rows=clust_prof.to_dict(orient="records"),
        fig_prep_json=_fig_to_json(fig_prep),
        fig_sup_json=_fig_to_json(fig_sup),
    )


@bp.route("/about")
def about():
    return render_template("about.html", active="about")


@bp.route("/figures/<path:filename>")
def serve_figure(filename: str):
    return send_from_directory(FIGURES_DIR, filename)


@bp.route("/sample/<path:filename>")
def download_sample(filename: str):
    if filename != "demo_test_games.csv":
        return jsonify({"error": "File not found"}), 404
    return send_from_directory(DATA_DIR, filename, as_attachment=True)


@bp.route("/api/health")
def api_health():
    store = _store()
    return jsonify(
        {
            "status": "ok",
            "best_regressor": store["sup_notes"]["best_regressor"],
            "best_classifier": store["sup_notes"]["best_classifier"],
            "clusters": len(store["clustering_meta"]["cluster_labels"]),
        }
    )


@bp.route("/api/predict", methods=["POST"])
def api_predict():
    store = _store()
    payload = request.get_json(silent=True) or {}
    row = {col: payload.get(col) for col in ALL_INPUT_FEATURES}
    df = pd.DataFrame([row])
    res = _predict_dataframe(
        df,
        store,
        reg_choice=payload.get("reg_model", "Best (5-Fold CV Selected)"),
        clf_choice=payload.get("clf_model", "Best (5-Fold CV Selected)"),
        threshold=float(payload.get("threshold", HIT_THRESHOLD)),
    ).iloc[0]
    return jsonify(
        {
            "predicted_global_sales_m": float(res["Predicted_Global_Sales_M"]),
            "hit_probability": float(res["Hit_Probability"]),
            "predicted_is_hit": int(res["Predicted_Is_Hit"]),
            "hit_label": res["Hit_Label"],
            "game_age": float(res["Game_Age"]),
            "score_diff": float(res["Score_Diff"]),
            "cluster_id": int(res["Cluster_ID"]),
            "cluster_name": res["Cluster_Name"],
        }
    )


@bp.route("/api/predict/batch", methods=["POST"])
def api_predict_batch():
    store = _store()
    if "file" not in request.files:
        return jsonify({"error": "Missing multipart 'file' field"}), 400
    df = pd.read_csv(request.files["file"])
    pred = _predict_dataframe(df, store)
    return jsonify({"rows": len(pred), "predictions": pred.fillna("").to_dict(orient="records")})
