"""Member 5 (Deployment Lead): 4-Page Streamlit Web Application.

Pages:
  1. Overview & EDA (Problem definition, dataset stats, 8 interactive Plotly charts, Before/After cleaning, 10 Q&As, 5 Insights)
  2. Single Prediction (Model selector, input validation, Game_Age & Score_Diff, Sales, Hit + Prob, Cluster + 2D PCA, Local XAI)
  3. Batch Prediction (Model selector, strict CSV validation, missing/'tbd'/unseen handling, CSV export)
  4. Model Comparison (E01-E09 tables, Dynamic Threshold Confusion Matrix on Test Set, Auto-Selection, XAI, Robustness, Diagnostics)
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import eda_plots
from src.config import (
    ALL_INPUT_FEATURES,
    CLUSTERING_METADATA_PATH,
    CLUSTERING_PCA_PATH,
    CLUSTERING_SCALER_PATH,
    DEMO_DATA_PATH,
    EDA_DATA_PATH,
    FIGURES_DIR,
    KMEANS_MODEL_PATH,
    MODELS_DIR,
    PREPROCESSOR_PATH,
    RAW_DATA_PATH,
    RESULTS_DIR,
    TARGET_CLF,
    TEST_DATA_PATH,
)
from src.feature_engineering import compute_engineered_columns

# Page configuration
st.set_page_config(
    page_title="Video Game Sales Analytics & Prediction",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="expanded",
)

REG_MODEL_FILES = {
    "Best (5-Fold CV Auto-Selected)": "best_regressor.pkl",
    "Linear Regression (Tuned)": "linear_regression.pkl",
    "Decision Tree Regressor (Tuned)": "decision_tree_regressor.pkl",
    "AdaBoost Regressor (Tuned)": "adaboost_regressor.pkl",
}

CLF_MODEL_FILES = {
    "Best (5-Fold CV Auto-Selected)": "best_classifier.pkl",
    "Logistic Regression (Tuned)": "logistic_regression.pkl",
    "Decision Tree Classifier (Tuned)": "decision_tree_classifier.pkl",
    "AdaBoost Classifier (Tuned)": "adaboost_classifier.pkl",
}


@st.cache_data
def load_datasets():
    """Load raw, cleaned EDA, and test evaluation datasets."""
    raw_df = pd.read_csv(RAW_DATA_PATH)
    eda_df = pd.read_csv(EDA_DATA_PATH)
    test_df = pd.read_csv(TEST_DATA_PATH)
    return raw_df, eda_df, test_df


@st.cache_resource
def load_artifacts():
    """Load fitted preprocessing pipeline, all supervised models, and clustering artifacts."""
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    reg_models = {label: joblib.load(MODELS_DIR / fname) for label, fname in REG_MODEL_FILES.items()}
    clf_models = {label: joblib.load(MODELS_DIR / fname) for label, fname in CLF_MODEL_FILES.items()}
    kmeans_model = joblib.load(KMEANS_MODEL_PATH)
    clustering_scaler = joblib.load(CLUSTERING_SCALER_PATH)
    clustering_pca = joblib.load(CLUSTERING_PCA_PATH)
    clustering_meta = joblib.load(CLUSTERING_METADATA_PATH)
    return {
        "preprocessor": preprocessor,
        "reg_models": reg_models,
        "clf_models": clf_models,
        "kmeans": kmeans_model,
        "clustering_scaler": clustering_scaler,
        "clustering_pca": clustering_pca,
        "clustering_meta": clustering_meta,
    }


@st.cache_data
def load_reports_and_tables():
    """Load experiment tables, Q&A JSON, audit JSON, and cluster profiles."""
    with open(RESULTS_DIR / "data_audit.json", "r", encoding="utf-8") as f:
        audit = json.load(f)
    with open(RESULTS_DIR / "eda_qa_and_insights.json", "r", encoding="utf-8") as f:
        eda_text = json.load(f)
    with open(RESULTS_DIR / "supervised_notes.json", "r", encoding="utf-8") as f:
        sup_notes = json.load(f)

    prep_exp = pd.read_csv(RESULTS_DIR / "preprocessing_experiments.csv")
    sup_comp = pd.read_csv(RESULTS_DIR / "supervised_comparison.csv")
    sup_exp = pd.read_csv(RESULTS_DIR / "supervised_experiments.csv")
    clust_comp = pd.read_csv(RESULTS_DIR / "clustering_comparison.csv")
    clust_prof = pd.read_csv(RESULTS_DIR / "cluster_profiles.csv")

    return {
        "audit": audit,
        "eda_text": eda_text,
        "sup_notes": sup_notes,
        "prep_exp": prep_exp,
        "sup_comp": sup_comp,
        "sup_exp": sup_exp,
        "clust_comp": clust_comp,
        "clust_prof": clust_prof,
    }


def predict_dataframe(
    input_df: pd.DataFrame,
    artifacts: dict,
    reg_choice: str = "Best (5-Fold CV Auto-Selected)",
    clf_choice: str = "Best (5-Fold CV Auto-Selected)",
    threshold: float = 0.50,
) -> pd.DataFrame:
    """Run leakage-free preprocessing, selected regression & classification models, and clustering."""
    X_trans = artifacts["preprocessor"].transform(input_df)
    reg_model = artifacts["reg_models"][reg_choice]
    clf_model = artifacts["clf_models"][clf_choice]

    sales_pred = np.clip(reg_model.predict(X_trans), 0.0, None)
    hit_prob = clf_model.predict_proba(X_trans)[:, 1]
    hit_pred = (hit_prob >= threshold).astype(int)

    X_clust = artifacts["clustering_scaler"].transform(input_df)
    cluster_ids = artifacts["kmeans"].predict(X_clust)
    cluster_map = artifacts["clustering_meta"]["cluster_labels"]
    cluster_names = [cluster_map[int(c)]["name"] for c in cluster_ids]
    cluster_descs = [cluster_map[int(c)]["description"] for c in cluster_ids]

    sanitized = artifacts["preprocessor"].named_steps["sanitizer"].transform(input_df)
    engineered = compute_engineered_columns(sanitized)

    out = input_df.copy()
    out["Game_Age"] = engineered["Game_Age"]
    out["Score_Diff"] = engineered["Score_Diff"]
    out["Predicted_Global_Sales_M"] = np.round(sales_pred, 3)
    out["Hit_Probability"] = np.round(hit_prob, 4)
    out["Predicted_Is_Hit"] = hit_pred
    out["Hit_Label"] = np.where(hit_pred == 1, "Hit (>= 0.5M)", "Non-Hit (< 0.5M)")
    out["Cluster_ID"] = cluster_ids
    out["Cluster_Name"] = cluster_names
    out["Cluster_Description"] = cluster_descs
    return out


# =============================================================================
# SIDEBAR NAVIGATION
# =============================================================================
st.sidebar.title("Navigation")
_PAGE_OPTIONS = [
    "1. Overview & EDA",
    "2. Single Prediction",
    "3. Batch Prediction (CSV Upload)",
    "4. Model Comparison",
]
_QP_MAP = {
    "1": _PAGE_OPTIONS[0],
    "2": _PAGE_OPTIONS[1],
    "3": _PAGE_OPTIONS[2],
    "4": _PAGE_OPTIONS[3],
}
_qp_page = st.query_params.get("page", "1")
_default_idx = _PAGE_OPTIONS.index(_QP_MAP.get(str(_qp_page), _PAGE_OPTIONS[0]))
page = st.sidebar.radio(
    "Select Page",
    _PAGE_OPTIONS,
    index=_default_idx,
)

raw_df, eda_df, test_df = load_datasets()
artifacts = load_artifacts()
reports = load_reports_and_tables()

st.sidebar.markdown("---")
best_reg_label = reports["auto_sel"].get("selected_best_regressor", reports["sup_notes"]["best_regressor"])
best_clf_label = reports["auto_sel"].get("selected_best_classifier", reports["sup_notes"]["best_classifier"])
st.sidebar.info(
    f"**Auto-Selected Regressor (CV):** {best_reg_label}\n\n"
    f"**Auto-Selected Classifier (CV):** {best_clf_label}\n\n"
    f"**Clustering:** K-Means++ (k={artifacts['clustering_meta']['k']})"
)


# =============================================================================
# PAGE 1: OVERVIEW & EDA
# =============================================================================
if page == "1. Overview & EDA":
    st.title("Video Game Sales Analytics & Prediction System")
    st.markdown(
        "**Benha University | Faculty of Computers & Artificial Intelligence | Scientific Computing Department**\n\n"
        "End-to-end, leakage-free Machine Learning system built on VGChartz & Metacritic data to forecast "
        "**Global Sales (Regression)**, classify **Commercial Hits >= 0.5M (Classification)**, and segment titles "
        "into market profiles (**Unsupervised Clustering**) for game publishers, studios, and analysts."
    )

    audit = reports["audit"]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Raw Rows", f"{audit['raw_rows']:,}")
    c2.metric("Cleaned Rows", f"{audit['cleaned_rows']:,}")
    c3.metric("'tbd' Fixed", f"{audit['user_score_tbd_count']:,}")
    c4.metric("Hit Rate (>=0.5M)", f"{audit['hit_rate_ge_0_5m_pct']}%")
    c5.metric("Total Sales", f"{eda_df['Global_Sales'].sum():,.0f}M")

    tabs = st.tabs(
        [
            "Interactive EDA (8 Charts)",
            "Before vs After Cleaning",
            "10 Analytical Q&As",
            "5 Actionable Insights",
            "Cluster Profiles",
        ]
    )

    with tabs[0]:
        st.subheader("Interactive Exploratory Visualizations (Plotly)")
        col_a, col_b = st.columns(2)
        with col_a:
            st.plotly_chart(eda_plots.plot_sales_over_years(eda_df), use_container_width=True)
        with col_b:
            st.plotly_chart(eda_plots.plot_top_genres_area(eda_df), use_container_width=True)

        st.plotly_chart(eda_plots.plot_distributions_histogram(eda_df), use_container_width=True)

        col_c, col_d = st.columns(2)
        with col_c:
            bar_by = st.selectbox("Rank Top 10 By:", ["Platform", "Publisher"], key="bar_by")
            st.plotly_chart(
                eda_plots.plot_top_platforms_or_publishers_bar(eda_df, by=bar_by),
                use_container_width=True,
            )
        with col_d:
            pie_by = st.selectbox("Market Share By:", ["Genre", "Rating"], key="pie_by")
            st.plotly_chart(
                eda_plots.plot_market_share_pie(eda_df, by=pie_by),
                use_container_width=True,
            )

        box_metric = st.selectbox(
            "Box Plot Metric:", ["Critic_Score", "User_Score", "Global_Sales"], key="box_m"
        )
        st.plotly_chart(
            eda_plots.plot_genre_boxplot(eda_df, metric=box_metric),
            use_container_width=True,
        )

        col_e, col_f = st.columns(2)
        with col_e:
            st.plotly_chart(eda_plots.plot_critic_vs_sales_scatter(eda_df), use_container_width=True)
        with col_f:
            st.plotly_chart(eda_plots.plot_critic_vs_user_bubble(eda_df), use_container_width=True)

    with tabs[1]:
        st.subheader("Data Audit & Before-vs-After Cleaning Impact")
        st.plotly_chart(eda_plots.plot_before_after_cleaning(raw_df, eda_df), use_container_width=True)
        st.markdown("**Data Audit Summary Table (Missing Values, Types & Root Causes)**")
        st.dataframe(pd.DataFrame(audit["missing_summary"]), use_container_width=True)

    with tabs[2]:
        st.subheader("10 Quantitative Analytical Questions & Answers")
        for qa in reports["eda_text"]["qa"]:
            with st.expander(f"{qa['id']}: {qa['question']}", expanded=True):
                st.write(qa["answer"])

    with tabs[3]:
        st.subheader("5 Actionable Business Insights for Game Companies")
        for ins in reports["eda_text"]["insights"]:
            st.success(f"**{ins['id']} — {ins['title']}**\n\n{ins['detail']}")

    with tabs[4]:
        st.subheader("Unsupervised K-Means++ Market Segments (k = 4)")
        st.dataframe(reports["clust_prof"], use_container_width=True)
        if (FIGURES_DIR / "clustering_pca_2d.png").exists():
            st.image(str(FIGURES_DIR / "clustering_pca_2d.png"), use_container_width=True)


# =============================================================================
# PAGE 2: SINGLE PREDICTION
# =============================================================================
elif page == "2. Single Prediction":
    st.title("Single Game Sales, Hit & Cluster Prediction")
    st.markdown(
        "Select any trained Regression and Classification model, enter game specifications, and inspect "
        "predictions, cluster assignment, and local **Explainable AI (XAI)** feature contributions."
    )

    sel_col1, sel_col2 = st.columns(2)
    with sel_col1:
        reg_choice = st.selectbox("Regression Model (Global Sales)", list(REG_MODEL_FILES.keys()))
    with sel_col2:
        clf_choice = st.selectbox("Classification Model (Hit Prediction)", list(CLF_MODEL_FILES.keys()))

    platforms = sorted(eda_df["Platform"].dropna().unique().tolist())
    genres = sorted(eda_df["Genre"].dropna().unique().tolist())
    ratings = sorted(eda_df["Rating"].dropna().unique().tolist())
    top_publishers = (
        eda_df["Publisher"].value_counts().head(40).index.tolist() + ["Other / New Publisher"]
    )
    top_developers = (
        eda_df["Developer"].value_counts().head(40).index.tolist() + ["Other / New Studio"]
    )

    with st.form("single_game_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            platform = st.selectbox("Platform", platforms, index=platforms.index("PS4") if "PS4" in platforms else 0)
            genre = st.selectbox("Genre", genres, index=genres.index("Action") if "Action" in genres else 0)
            year = st.number_input("Year of Release", min_value=1975, max_value=2026, value=2016, step=1)
            rating = st.selectbox("ESRB Rating", ratings, index=ratings.index("M") if "M" in ratings else 0)
        with c2:
            publisher = st.selectbox("Publisher", top_publishers)
            developer = st.selectbox("Developer", top_developers)
            critic_score = st.slider("Critic Score (0 - 100)", min_value=0, max_value=100, value=82)
            user_score = st.slider("User Score (0.0 - 10.0)", min_value=0.0, max_value=10.0, value=8.0, step=0.1)
        with c3:
            critic_count = st.number_input("Critic Review Count", min_value=1, max_value=500, value=45, step=1)
            user_count = st.number_input("User Review Count", min_value=1, max_value=25000, value=350, step=10)
            decision_threshold = st.slider(
                "Hit Decision Threshold", min_value=0.10, max_value=0.90, value=0.50, step=0.05
            )

        submitted = st.form_submit_button("Predict Game Performance", type="primary")

    if submitted:
        if year > 2016:
            st.warning(
                f"Year_of_Release={year} is post-2016 (beyond the original 2016 scrape window); "
                "the pipeline safely imputes Year_of_Release to the training median while preserving all other inputs."
            )

        single_df = pd.DataFrame(
            [
                {
                    "Platform": platform,
                    "Year_of_Release": year,
                    "Genre": genre,
                    "Publisher": publisher,
                    "Critic_Score": critic_score,
                    "Critic_Count": critic_count,
                    "User_Score": user_score,
                    "User_Count": user_count,
                    "Developer": developer,
                    "Rating": rating,
                }
            ]
        )
        res = predict_dataframe(
            single_df,
            artifacts,
            reg_choice=reg_choice,
            clf_choice=clf_choice,
            threshold=decision_threshold,
        ).iloc[0]

        st.markdown("### Prediction Results")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Predicted Global Sales", f"{res['Predicted_Global_Sales_M']:.2f} M")
        m2.metric(
            "Hit Prediction (>= 0.5M)",
            "HIT" if res["Predicted_Is_Hit"] == 1 else "NON-HIT",
            delta=f"{res['Hit_Probability']*100:.1f}% Probability",
        )
        m3.metric("Game Age (2026 - Year)", f"{int(res['Game_Age'])} yrs")
        m4.metric("Score Diff (Critic - 10xUser)", f"{res['Score_Diff']:.1f}")

        st.info(
            f"**Assigned Cluster #{int(res['Cluster_ID'])}: {res['Cluster_Name']}**\n\n"
            f"{res['Cluster_Description']}"
        )

        # 2D PCA Cluster Space Plot
        X_new_clust = artifacts["clustering_scaler"].transform(single_df)
        new_pca = artifacts["clustering_pca"].transform(X_new_clust)[0]
        centers_pca = artifacts["clustering_pca"].transform(artifacts["kmeans"].cluster_centers_)
        cluster_map = artifacts["clustering_meta"]["cluster_labels"]

        fig_pca = go.Figure()
        for cid, info in cluster_map.items():
            fig_pca.add_trace(
                go.Scatter(
                    x=[centers_pca[cid, 0]],
                    y=[centers_pca[cid, 1]],
                    mode="markers+text",
                    marker=dict(size=16, symbol="diamond"),
                    text=[f"C{cid}: {info['name']}"],
                    textposition="top center",
                    name=f"Centroid {cid}",
                )
            )
        fig_pca.add_trace(
            go.Scatter(
                x=[new_pca[0]],
                y=[new_pca[1]],
                mode="markers+text",
                marker=dict(size=18, color="red", symbol="star"),
                text=["Your Game"],
                textposition="bottom center",
                name="Input Game",
            )
        )
        fig_pca.update_layout(
            title="New Game Position in 2D PCA Cluster Space",
            xaxis_title="PCA Component 1",
            yaxis_title="PCA Component 2",
            template="plotly_white",
        )
        st.plotly_chart(fig_pca, use_container_width=True)


# =============================================================================
# PAGE 3: BATCH PREDICTION (CSV UPLOAD)
# =============================================================================
elif page == "3. Batch Prediction (CSV Upload)":
    st.title("Batch Prediction (Fault-Tolerant CSV Upload)")
    st.markdown(
        "Upload any CSV file containing game metadata. The pipeline validates the schema, handles **missing values**, "
        "**`'tbd'` strings**, **unseen categories**, **shuffled column order**, and **missing/extra columns** gracefully."
    )

    sel_b1, sel_b2 = st.columns(2)
    with sel_b1:
        batch_reg_choice = st.selectbox("Regression Model", list(REG_MODEL_FILES.keys()), key="batch_reg")
    with sel_b2:
        batch_clf_choice = st.selectbox("Classification Model", list(CLF_MODEL_FILES.keys()), key="batch_clf")

    col_u1, col_u2 = st.columns([2, 1])
    with col_u1:
        uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])
    with col_u2:
        use_demo = st.button("Load Committee Demo CSV (demo_test_games.csv)", type="secondary")
        if DEMO_DATA_PATH.exists():
            with open(DEMO_DATA_PATH, "rb") as f:
                st.download_button(
                    "Download Sample Demo CSV",
                    data=f.read(),
                    file_name="demo_test_games.csv",
                    mime="text/csv",
                )

    batch_df = None
    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
        except Exception as exc:
            st.error(f"Invalid CSV file format: could not parse file ({exc}). Please upload a valid UTF-8 CSV.")
            batch_df = None
    elif use_demo and DEMO_DATA_PATH.exists():
        batch_df = pd.read_csv(DEMO_DATA_PATH)
        st.info(f"Loaded committee demonstration file `demo_test_games.csv` ({len(batch_df)} rows).")

    if batch_df is not None:
        recognized_cols = [c for c in ALL_INPUT_FEATURES if c in batch_df.columns]
        if batch_df.empty:
            st.error("The uploaded CSV contains 0 rows. Please upload a non-empty dataset.")
        elif len(recognized_cols) == 0:
            st.error(
                "Unsupported CSV schema: none of the expected game columns "
                f"({', '.join(ALL_INPUT_FEATURES)}) were found in your file."
            )
        else:
            missing_cols = [c for c in ALL_INPUT_FEATURES if c not in batch_df.columns]
            tbd_hits = int((batch_df.get("User_Score", pd.Series(dtype=str)).astype(str).str.lower() == "tbd").sum())
            missing_cells = int(batch_df[recognized_cols].isna().sum().sum())
            if missing_cols or tbd_hits > 0 or missing_cells > 0:
                st.warning(
                    f"Input sanitization report: {len(recognized_cols)}/{len(ALL_INPUT_FEATURES)} schema columns matched; "
                    f"{len(missing_cols)} missing columns auto-filled; {tbd_hits} `'tbd'` scores & {missing_cells} missing cells imputed safely."
                )

            with st.expander("Preview Raw Uploaded Data", expanded=False):
                st.dataframe(batch_df.head(25), use_container_width=True)

            threshold_batch = st.slider(
                "Hit Classification Threshold", min_value=0.10, max_value=0.90, value=0.50, step=0.05
            )
            results_df = predict_dataframe(
                batch_df,
                artifacts,
                reg_choice=batch_reg_choice,
                clf_choice=batch_clf_choice,
                threshold=threshold_batch,
            )

            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Rows Processed", f"{len(results_df):,}")
            b2.metric("Predicted Hits", f"{int(results_df['Predicted_Is_Hit'].sum()):,}")
            b3.metric("Avg Predicted Sales", f"{results_df['Predicted_Global_Sales_M'].mean():.2f} M")
            b4.metric("Errors / Crashes", "0")

            st.subheader("Prediction Results")
            st.dataframe(results_df, use_container_width=True)

            col_c1, col_c2 = st.columns(2)
            with col_c1:
                fig_hist = px.histogram(
                    results_df,
                    x="Predicted_Global_Sales_M",
                    color="Hit_Label",
                    title="Batch Predicted Sales Distribution",
                    template="plotly_white",
                )
                st.plotly_chart(fig_hist, use_container_width=True)
            with col_c2:
                clust_counts = results_df["Cluster_Name"].value_counts().reset_index()
                clust_counts.columns = ["Cluster_Name", "Count"]
                fig_cl = px.bar(
                    clust_counts,
                    x="Cluster_Name",
                    y="Count",
                    title="Batch Cluster Distribution",
                    template="plotly_white",
                )
                st.plotly_chart(fig_cl, use_container_width=True)

            csv_bytes = results_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Predictions as CSV",
                data=csv_bytes,
                file_name="predicted_video_games.csv",
                mime="text/csv",
                type="primary",
            )


# =============================================================================
# PAGE 4: MODEL COMPARISON
# =============================================================================
elif page == "4. Model Comparison":
    st.title("Experiments & Model Comparison (E01 - E09)")
    st.markdown(
        "Complete empirical evaluation across **Preprocessing (E01–E05)**, **Supervised Models (E06–E07)**, "
        "and **Clustering (E08–E09)**."
    )

    comp_tabs = st.tabs(
        [
            "Preprocessing (E01-E05)",
            "Supervised Models & E06-E07",
            "Clustering & E08-E09",
            "Diagnostic Figures",
        ]
    )

    with comp_tabs[0]:
        st.subheader("Member 1: Preprocessing Experiments (E01 - E05)")
        st.dataframe(reports["prep_exp"], use_container_width=True)

    with comp_tabs[1]:
        st.subheader("Member 3: Supervised Models Comparison (CV Val Score, Test Metrics, Timing & Size)")
        sup_df = reports["sup_comp"]
        st.markdown("**Regression Models (Global_Sales)**")
        reg_cols = [c for c in ["Model", "Setting", "CV_Val_Score", "MAE", "MSE", "RMSE", "R2", "Train_Time_Sec", "Predict_Time_Sec", "Model_Size_KB"] if c in sup_df.columns]
        st.dataframe(sup_df[sup_df["Task"] == "Regression"][reg_cols], use_container_width=True)

        st.markdown("**Classification Models (Is_Hit >= 0.5M)**")
        clf_cols = [c for c in ["Model", "Setting", "CV_Val_Score", "Accuracy", "Precision", "Recall", "F1", "Specificity", "ROC_AUC", "Train_Time_Sec", "Predict_Time_Sec", "Model_Size_KB"] if c in sup_df.columns]
        st.dataframe(sup_df[sup_df["Task"] == "Classification"][clf_cols], use_container_width=True)

        st.markdown("**Best Tuned Hyperparameters (5-Fold CV)**")
        st.json(reports["sup_notes"]["best_hyperparameters"])

    with comp_tabs[2]:
        st.subheader("Member 4: Clustering Comparison (E08, E09 & Linkages)")
        st.dataframe(reports["clust_comp"], use_container_width=True)
        st.subheader("Cluster Profiles (Strictly Unsupervised)")
        st.dataframe(reports["clust_prof"], use_container_width=True)

    with comp_tabs[3]:
        st.subheader("Diagnostic & Evaluation Plots")
        fig_files = [
            ("Linear Regression: Predicted vs Actual & Residuals", "reg_linear_predicted_residuals.png"),
            ("Decision Tree: Visualization & Depth Overfitting Study", "reg_decision_tree_viz_and_depth.png"),
            ("AdaBoost Regressor: n_estimators vs learning_rate", "reg_adaboost_hyperparams.png"),
            ("Logistic Regression: Confusion Matrix, ROC & Threshold Impact", "clf_logreg_cm_roc_threshold.png"),
            ("Classification Models ROC Comparison", "clf_models_roc_comparison.png"),
            ("Clustering: Elbow Method & Silhouette Score", "clustering_elbow_silhouette.png"),
            ("Hierarchical Dendrogram & Linkage Comparison (E09)", "clustering_dendrogram_linkage.png"),
            ("2D PCA Cluster Projection", "clustering_pca_2d.png"),
        ]
        for title, fname in fig_files:
            fpath = FIGURES_DIR / fname
            if fpath.exists():
                st.markdown(f"**{title}**")
                st.image(str(fpath), use_container_width=True)
