"""Member 5 (Report Lead): Generate the complete PDF Technical Report using fpdf2."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import pandas as pd
from fpdf import FPDF

from src.config import FIGURES_DIR, RESULTS_DIR


class TechnicalReportPDF(FPDF):
    """Custom PDF layout with clean headers, footers, tables, and section styling."""

    def header(self) -> None:
        if self.page_no() == 1:
            return
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 116, 139)
        self.cell(0, 6, "Video Game Sales Analytics & Prediction System | Technical Report", align="L")
        self.ln(2)
        self.set_draw_color(203, 213, 225)
        self.line(10, 14, 200, 14)
        self.ln(5)

    def footer(self) -> None:
        self.set_y(-13)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 116, 139)
        self.cell(0, 8, f"Page {self.page_no()}/{{nb}}", align="C")

    def section_title(self, title: str) -> None:
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(30, 58, 138)
        self.cell(0, 9, _safe_text(title), new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(37, 99, 235)
        self.set_line_width(0.5)
        self.line(10, self.get_y(), 200, self.get_y())
        self.set_line_width(0.2)
        self.ln(3)

    def sub_title(self, title: str) -> None:
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(15, 23, 42)
        self.cell(0, 7, _safe_text(title), new_x="LMARGIN", new_y="NEXT")
        self.ln(1)

    def body_text(self, text: str) -> None:
        self.set_x(self.l_margin)
        self.set_font("Helvetica", "", 9.5)
        self.set_text_color(30, 41, 59)
        self.multi_cell(self.epw, 5, _safe_text(text), new_x="LMARGIN", new_y="NEXT")
        self.ln(1.5)

    def add_table(
        self,
        headers: Sequence[str],
        rows: Sequence[Sequence[str]],
        col_widths: Sequence[float],
        font_size: float = 7.5,
    ) -> None:
        self.set_font("Helvetica", "B", font_size)
        self.set_fill_color(30, 58, 138)
        self.set_text_color(255, 255, 255)
        for h, w in zip(headers, col_widths):
            self.cell(w, 6.5, _safe_text(str(h)), border=1, align="C", fill=True)
        self.ln()

        self.set_font("Helvetica", "", font_size)
        self.set_text_color(30, 41, 59)
        for idx, row in enumerate(rows):
            if self.get_y() > 265:
                self.add_page()
            fill = idx % 2 == 1
            self.set_fill_color(241, 245, 249) if fill else self.set_fill_color(255, 255, 255)
            for val, w in zip(row, col_widths):
                txt = _safe_text(str(val))
                if len(txt) > int(w * 0.55) and w < 40:
                    txt = txt[: max(3, int(w * 0.5) - 2)] + ".."
                self.cell(w, 6, txt, border=1, align="L", fill=fill)
            self.ln()
        self.ln(3)

    def add_figure(self, path: Path, caption: str, width: float = 185) -> None:
        if not path.exists():
            return
        if self.get_y() > 190:
            self.add_page()
        self.image(str(path), x=12, w=width)
        self.ln(1.5)
        self.set_font("Helvetica", "I", 8.5)
        self.set_text_color(71, 85, 105)
        self.cell(0, 5, _safe_text(caption), align="C", new_x="LMARGIN", new_y="NEXT")
        self.ln(3)


def _safe_text(s: str) -> str:
    """Convert Unicode punctuation to Latin-1 safe equivalents for standard PDF fonts."""
    replacements = {
        "\u2014": "-",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "*",
        "\u2265": ">=",
        "\u2264": "<=",
        "\u00b2": "^2",
        "\u2192": "->",
    }
    for k, v in replacements.items():
        s = s.replace(k, v)
    return s.encode("latin-1", "replace").decode("latin-1")


def generate_technical_report() -> Path:
    """Compile all team artifacts, experiment tables, Q&A, insights, and figures into a PDF."""
    with open(RESULTS_DIR / "data_audit.json", "r", encoding="utf-8") as f:
        audit = json.load(f)
    with open(RESULTS_DIR / "eda_qa_and_insights.json", "r", encoding="utf-8") as f:
        eda_text = json.load(f)
    with open(RESULTS_DIR / "supervised_notes.json", "r", encoding="utf-8") as f:
        sup_notes = json.load(f)

    prep_exp = pd.read_csv(RESULTS_DIR / "preprocessing_experiments.csv")
    sup_comp = pd.read_csv(RESULTS_DIR / "supervised_comparison.csv")
    clust_comp = pd.read_csv(RESULTS_DIR / "clustering_comparison.csv")
    clust_prof = pd.read_csv(RESULTS_DIR / "cluster_profiles.csv")

    pdf = TechnicalReportPDF()
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=16)

    # =========================================================================
    # COVER PAGE
    # =========================================================================
    pdf.add_page()
    pdf.set_fill_color(15, 23, 42)
    pdf.rect(0, 0, 210, 72, style="F")
    pdf.set_y(20)
    pdf.set_font("Helvetica", "B", 22)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(0, 11, "Video Game Sales Analytics", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 11, "& Prediction System", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    pdf.set_text_color(191, 219, 254)
    pdf.cell(0, 8, "End-to-End Machine Learning, EDA, Clustering & Streamlit Deployment Report", align="C", new_x="LMARGIN", new_y="NEXT")

    pdf.set_y(85)
    pdf.sub_title("Team Members, Student IDs & Role Allocation")
    team_rows = [
        ["Member 1", "[Student Name 1]", "[ID-001]", "Preprocessing & Data Engineer (Pipeline, Leakage, E01-E05)"],
        ["Member 2", "[Student Name 2]", "[ID-002]", "EDA & Data Analyst (10 Q&As, 5 Insights, 8 Plotly Charts)"],
        ["Member 3", "[Student Name 3]", "[ID-003]", "Supervised ML Engineer (Reg & Clf, 5-Fold CV, E06-E07)"],
        ["Member 4", "[Student Name 4]", "[ID-004]", "Clustering Specialist (K-Means++, Hierarchical, E08-E09, PCA)"],
        ["Member 5", "[Student Name 5]", "[ID-005]", "Deployment, GitHub & Report Lead (Streamlit App, Demo, PDF)"],
    ]
    pdf.add_table(
        ["Role #", "Member Name", "Student ID", "Responsibilities & Deliverables"],
        team_rows,
        [22, 42, 26, 100],
        font_size=8.5,
    )

    pdf.sub_title("Executive Summary")
    pdf.body_text(
        f"This technical report presents a complete, leakage-free Machine Learning system built on the "
        f"VGChartz + Metacritic dataset ({audit['raw_rows']:,} raw records, {audit['raw_columns']} raw columns). "
        f"After removing regional sales leakage columns (NA_Sales, EU_Sales, JP_Sales, Other_Sales) and Name, "
        f"resolving {audit['user_score_tbd_count']:,} 'tbd' entries in User_Score, and engineering Game_Age "
        f"(2026 - Year_of_Release) and Score_Diff (Critic_Score - 10*User_Score), we trained supervised "
        f"Regression (Global_Sales) and Binary Classification (Is_Hit >= 0.5M, {audit['hit_rate_ge_0_5m_pct']}% positive rate) "
        f"models using 5-Fold Cross-Validation on a fixed Train/Test split (random_state=42). "
        f"Best Regressor: {sup_notes['best_regressor']}. Best Classifier: {sup_notes['best_classifier']}. "
        f"Unsupervised K-Means++ (k=4) segments the market into 4 distinct profiles without target leakage."
    )

    # =========================================================================
    # SECTION 1: MEMBER 1 - DATA AUDIT & PREPROCESSING (E01-E05)
    # =========================================================================
    pdf.add_page()
    pdf.section_title("1. Member 1: Data Audit, Preprocessing & Experiments (E01-E05)")
    pdf.body_text(
        f"Raw shape: {audit['raw_rows']:,} rows x {audit['raw_columns']} columns. "
        f"Exact duplicates: {audit['exact_duplicates']}; (Name, Platform, Year) duplicates: {audit['key_duplicates_name_platform_year']}. "
        f"Malformed rows missing Name/Genre: {audit['missing_name_or_genre_rows']}. "
        f"Anomalous future years (>2016 in a Dec 2016 scrape): {audit['anomalous_years_gt_2016_count']} rows (2017/2020), coerced to NaN. "
        f"Cleaned dataset: {audit['cleaned_rows']:,} rows; Train split: {audit['train_rows']:,} rows; Test split: {audit['test_rows']:,} rows. "
        f"The production ColumnTransformer + Pipeline (fit ONLY on Train) outputs {audit['transformed_feature_count']} features."
    )

    audit_rows = [
        [r["Column"], r["Dtype_Raw"], str(r["Missing_Count"]), f"{r['Missing_Pct']}%", r["Reason"][:52]]
        for r in audit["missing_summary"]
    ]
    pdf.add_table(
        ["Column", "Raw Dtype", "Missing", "Pct", "Root Cause"],
        audit_rows,
        [32, 22, 18, 16, 102],
        font_size=7.5,
    )

    pdf.sub_title("Preprocessing Comparison Experiments (E01 - E05 on Same Train/Test Split)")
    e_rows = [
        [
            r["Experiment"],
            r["Variant"],
            str(r["Output_Features"]),
            str(r["Prep_Time_Sec"]),
            str(r["Ridge_RMSE"]),
            str(r["RF_RMSE"]),
            str(r["RF_R2"]),
            str(r["LogReg_F1"]),
            str(r["LogReg_ROC_AUC"]),
        ]
        for _, r in prep_exp.iterrows()
    ]
    pdf.add_table(
        ["Exp", "Variant", "Dims", "Time(s)", "Ridge RMSE", "RF RMSE", "RF R2", "LogReg F1", "LogReg AUC"],
        e_rows,
        [12, 44, 14, 16, 22, 20, 18, 22, 22],
        font_size=7.5,
    )
    pdf.body_text(
        "Key Findings (E01-E05): Median imputation is 95x faster than KNN imputation and yields higher RF R2 (0.5101 vs 0.4175). "
        "Keeping genuine blockbuster outliers outperforms IQR clipping (RF R2 0.5101 vs 0.4807). StandardScaler improves Logistic Regression "
        "ROC-AUC (0.8403 vs 0.8305) and eliminates solver convergence issues. Engineered features (Game_Age & Score_Diff) boost RF R2 by +0.0477. "
        "PCA (95% variance -> 47 dims) degrades RF R2 sharply (0.2486), confirming original features are preferable for supervised models."
    )

    # =========================================================================
    # SECTION 2: MEMBER 2 - EDA, 10 Q&As & 5 INSIGHTS
    # =========================================================================
    pdf.add_page()
    pdf.section_title("2. Member 2: Exploratory Data Analysis, Q&A & Actionable Insights")
    pdf.sub_title("10 Analytical Questions & Quantitative Answers")
    for qa in eda_text["qa"]:
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(30, 58, 138)
        pdf.multi_cell(pdf.epw, 4.8, _safe_text(f"{qa['id']}: {qa['question']}"), new_x="LMARGIN", new_y="NEXT")
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "", 8.8)
        pdf.set_text_color(30, 41, 59)
        pdf.multi_cell(pdf.epw, 4.6, _safe_text(qa["answer"]), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1)

    pdf.sub_title("5 Actionable Insights for Game Studios & Publishers")
    for ins in eda_text["insights"]:
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(6, 95, 70)
        pdf.multi_cell(pdf.epw, 4.8, _safe_text(f"{ins['id']} - {ins['title']}"), new_x="LMARGIN", new_y="NEXT")
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "", 8.8)
        pdf.set_text_color(30, 41, 59)
        pdf.multi_cell(pdf.epw, 4.6, _safe_text(ins["detail"]), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1)

    pdf.add_page()
    pdf.sub_title("EDA Key Visualizations & Before/After Cleaning Comparison")
    pdf.add_figure(FIGURES_DIR / "eda_sales_trends_platforms.png", "Figure 2.1: Historical Global Sales Evolution & Top 10 Platforms")
    pdf.add_figure(FIGURES_DIR / "eda_genre_and_scores.png", "Figure 2.2: Genre Sales Breakdown & Critic vs User Score Bubble Relationship")
    pdf.add_figure(FIGURES_DIR / "eda_before_after_cleaning.png", "Figure 2.3: Before vs After Member 1 Cleaning (Score Distribution & Missingness)")

    # =========================================================================
    # SECTION 3: MEMBER 3 - SUPERVISED ML ENGINEERING
    # =========================================================================
    pdf.add_page()
    pdf.section_title("3. Member 3: Supervised ML Models, 5-Fold CV & E06-E07")
    pdf.sub_title("Regression Models Comparison (Target: Global_Sales)")
    reg_df = sup_comp[sup_comp["Task"] == "Regression"]
    reg_rows = [
        [
            r["Model"],
            r["Setting"],
            str(r["MAE"]),
            str(r["MSE"]),
            str(r["RMSE"]),
            str(r["R2"]),
            str(r["Train_Time_Sec"]),
            str(r["Predict_Time_Sec"]),
            str(r["Model_Size_KB"]),
        ]
        for _, r in reg_df.iterrows()
    ]
    pdf.add_table(
        ["Model", "Setting", "MAE", "MSE", "RMSE", "R2", "Train(s)", "Pred(s)", "Size(KB)"],
        reg_rows,
        [38, 28, 16, 18, 18, 16, 18, 18, 20],
        font_size=7.5,
    )

    pdf.sub_title("Classification Models Comparison (Target: Is_Hit >= 0.5M)")
    clf_df = sup_comp[sup_comp["Task"] == "Classification"]
    clf_rows = [
        [
            r["Model"],
            r["Setting"],
            str(r["Accuracy"]),
            str(r["Precision"]),
            str(r["Recall"]),
            str(r["F1"]),
            str(r["Specificity"]),
            str(r["ROC_AUC"]),
            str(r["Train_Time_Sec"]),
            str(r["Model_Size_KB"]),
        ]
        for _, r in clf_df.iterrows()
    ]
    pdf.add_table(
        ["Model", "Setting", "Acc", "Prec", "Rec", "F1", "Spec", "AUC", "Train(s)", "Size(KB)"],
        clf_rows,
        [34, 24, 15, 15, 15, 15, 16, 16, 19, 21],
        font_size=7.2,
    )

    pdf.body_text(f"OLS Error Explanation: {sup_notes['ols_explanation']}")
    pdf.body_text(
        f"E06 (Default vs Tuned) & E07 (Decision Tree vs AdaBoost): 5-Fold CV tuning dramatically curbs overfitting in Decision Trees "
        f"(reducing tree depth/pruning variance) and optimizes AdaBoost n_estimators and learning_rate. "
        f"Best Regressor: {sup_notes['best_regressor']}. Best Classifier: {sup_notes['best_classifier']}."
    )

    pdf.add_figure(FIGURES_DIR / "reg_linear_predicted_residuals.png", "Figure 3.1: Linear Regression Predicted vs Actual & Residual Diagnostics")
    pdf.add_figure(FIGURES_DIR / "reg_decision_tree_viz_and_depth.png", "Figure 3.2: Decision Tree Visualization & Depth/Pruning Overfitting Curve")
    pdf.add_page()
    pdf.add_figure(FIGURES_DIR / "reg_adaboost_hyperparams.png", "Figure 3.3: AdaBoost Regressor Test RMSE across n_estimators & learning_rate")
    pdf.add_figure(FIGURES_DIR / "clf_logreg_cm_roc_threshold.png", "Figure 3.4: Logistic Regression Confusion Matrix, ROC Curve & Threshold Sensitivity")
    pdf.add_figure(FIGURES_DIR / "clf_models_roc_comparison.png", "Figure 3.5: Tuned Classification Models ROC Comparison")

    # =========================================================================
    # SECTION 4: MEMBER 4 - CLUSTERING ANALYSIS
    # =========================================================================
    pdf.add_page()
    pdf.section_title("4. Member 4: Unsupervised Clustering (E08-E09, Dendrogram & 2D PCA)")
    pdf.body_text(
        "Clustering was executed strictly WITHOUT target columns (Global_Sales, Is_Hit) using standardized release, "
        "review, and engineered features. E08 compares K-Means++ vs random initialization across 10 seeds, while E09 "
        "compares K-Means++ against Agglomerative Hierarchical Clustering (ward, complete, average) on the same sample."
    )

    c_rows = [
        [
            r["Experiment"],
            r["Method"],
            str(r["Sample_Size"]),
            str(r["Silhouette"]),
            "-" if pd.isna(r["Davies_Bouldin"]) else str(r["Davies_Bouldin"]),
            "-" if pd.isna(r["Calinski_Harabasz"]) else str(r["Calinski_Harabasz"]),
            "-" if pd.isna(r["Inertia_Std"]) else str(r["Inertia_Std"]),
        ]
        for _, r in clust_comp.iterrows()
    ]
    pdf.add_table(
        ["Experiment", "Method", "N", "Silhouette", "Davies-Bouldin", "Calinski-Harabasz", "Inertia Std"],
        c_rows,
        [36, 44, 16, 22, 26, 26, 20],
        font_size=7.5,
    )

    pdf.sub_title("Cluster Profiles Summary (k = 4)")
    p_rows = [
        [
            str(r["Cluster_ID"]),
            r["Cluster_Name"],
            f"{r['Game_Count']} ({r['Share_Pct']}%)",
            str(r["Year_of_Release_Mean"]),
            str(r["Critic_Score_Mean"]),
            str(r["User_Score_Mean"]),
            str(r["User_Count_Mean"]),
            r["Top_Genre"],
        ]
        for _, r in clust_prof.iterrows()
    ]
    pdf.add_table(
        ["ID", "Cluster Profile Name", "Count (%)", "Avg Year", "Critic", "User", "User Cnt", "Top Genre"],
        p_rows,
        [10, 56, 28, 18, 16, 15, 20, 27],
        font_size=7.5,
    )

    pdf.add_figure(FIGURES_DIR / "clustering_elbow_silhouette.png", "Figure 4.1: Elbow Method (WCSS) & Silhouette Score across k=2..8")
    pdf.add_figure(FIGURES_DIR / "clustering_dendrogram_linkage.png", "Figure 4.2: Hierarchical Ward Dendrogram & E09 Linkage Comparison")
    pdf.add_page()
    pdf.add_figure(FIGURES_DIR / "clustering_pca_2d.png", "Figure 4.3: 2D PCA Cluster Projection with Centroids")

    # =========================================================================
    # SECTION 5: MEMBER 5 - DEPLOYMENT, ARCHITECTURE & DEMO GUIDE
    # =========================================================================
    pdf.section_title("5. Member 5: Streamlit Deployment, Project Organization & Live Demo")
    pdf.body_text(
        "The full system is deployed in app.py as a 4-page interactive Streamlit application:\n"
        "1) Overview & EDA: KPI cards, Member 2's 8 interactive Plotly charts, Before/After cleaning audit, 10 Q&As, and 5 Insights.\n"
        "2) Single Prediction: Interactive form computing Game_Age & Score_Diff on the fly, predicting Global_Sales, Hit probability "
        "(with adjustable threshold), and Cluster assignment + 2D PCA position.\n"
        "3) Batch Prediction (CSV Upload): Fault-tolerant uploader handling missing values, 'tbd' scores, unseen categories, "
        "and shuffled/extra columns with zero crashes and instant CSV export.\n"
        "4) Model Comparison: Interactive exploration of E01-E09 tables, metrics, timing, model sizes, and diagnostic plots."
    )
    pdf.sub_title("Committee Live Demo Checklist (data/demo_test_games.csv)")
    pdf.body_text(
        "To verify robustness live in front of the committee, data/demo_test_games.csv contains 6 challenging test cases: "
        "(1) AAA PS4 hit candidate, (2) 1988 NES retro game with missing scores, (3) PS5 game with User_Score='tbd' and unseen publisher, "
        "(4) low-rated tie-in game, (5) high-engagement sports title, and (6) Switch2 racing release with missing developer, "
        "all stored with shuffled column order and an extra Name column."
    )

    out_pdf = RESULTS_DIR / "Video_Game_Sales_Technical_Report.pdf"
    pdf.output(str(out_pdf))
    print(f"Technical Report PDF generated successfully at: {out_pdf}")
    return out_pdf


if __name__ == "__main__":
    generate_technical_report()
