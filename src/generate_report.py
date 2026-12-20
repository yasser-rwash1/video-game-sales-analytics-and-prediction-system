"""Member 5 (Report Lead): Generate the complete Benha University PDF Technical Report using fpdf2."""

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
        self.cell(0, 6, "Benha University | FCAI | Video Game Sales Analytics & Prediction System", align="L")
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
        self.set_x(self.l_margin)
        self.set_font("Helvetica", "B", 13.5)
        self.set_text_color(30, 58, 138)
        self.cell(0, 9, _safe_text(title), new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(37, 99, 235)
        self.set_line_width(0.5)
        self.line(10, self.get_y(), 200, self.get_y())
        self.set_line_width(0.2)
        self.ln(3)

    def sub_title(self, title: str) -> None:
        self.set_x(self.l_margin)
        self.set_font("Helvetica", "B", 10.5)
        self.set_text_color(15, 23, 42)
        self.cell(0, 7, _safe_text(title), new_x="LMARGIN", new_y="NEXT")
        self.ln(1)

    def body_text(self, text: str) -> None:
        self.set_x(self.l_margin)
        self.set_font("Helvetica", "", 9.2)
        self.set_text_color(30, 41, 59)
        self.multi_cell(self.epw, 4.8, _safe_text(text), new_x="LMARGIN", new_y="NEXT")
        self.ln(1.5)

    def add_table(
        self,
        headers: Sequence[str],
        rows: Sequence[Sequence[str]],
        col_widths: Sequence[float],
        font_size: float = 7.5,
    ) -> None:
        self.set_x(self.l_margin)
        self.set_font("Helvetica", "B", font_size)
        self.set_fill_color(30, 58, 138)
        self.set_text_color(255, 255, 255)
        for h, w in zip(headers, col_widths):
            self.cell(w, 6.2, _safe_text(str(h)), border=1, align="C", fill=True)
        self.ln()

        self.set_font("Helvetica", "", font_size)
        self.set_text_color(30, 41, 59)
        for idx, row in enumerate(rows):
            if self.get_y() > 265:
                self.add_page()
            self.set_x(self.l_margin)
            fill = idx % 2 == 1
            self.set_fill_color(241, 245, 249) if fill else self.set_fill_color(255, 255, 255)
            for val, w in zip(row, col_widths):
                txt = _safe_text(str(val))
                max_chars = max(4, int(w * 0.55))
                if len(txt) > max_chars and w < 65:
                    txt = txt[: max_chars - 2] + ".."
                self.cell(w, 5.8, txt, border=1, align="L", fill=fill)
            self.ln()
        self.ln(3)

    def add_figure(self, path: Path, caption: str, width: float = 182) -> None:
        if not path.exists() or path.stat().st_size < 15000:
            return
        if self.get_y() > 185:
            self.add_page()
        self.image(str(path), x=14, w=width)
        self.ln(1.5)
        self.set_x(self.l_margin)
        self.set_font("Helvetica", "I", 8.3)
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
    """Compile all team artifacts, experiment tables, Q&A, bonus evidence, screenshots, and figures into a PDF."""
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
    # COVER PAGE (Benha University Official Format)
    # =========================================================================
    pdf.add_page()
    pdf.set_fill_color(15, 23, 42)
    pdf.rect(0, 0, 210, 76, style="F")

    pdf.set_y(11)
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(147, 197, 253)
    pdf.cell(0, 6, "BENHA UNIVERSITY  |  FACULTY OF COMPUTERS & ARTIFICIAL INTELLIGENCE", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(203, 213, 225)
    pdf.cell(0, 6, "Fourth Year  |  Scientific Computing Department  |  Course: Data Science", align="C", new_x="LMARGIN", new_y="NEXT")

    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 21)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(0, 10, "Video Game Sales Analytics", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 10, "& Prediction System", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10.5)
    pdf.set_text_color(191, 219, 254)
    pdf.cell(0, 7, "End-to-End Machine Learning System: From Raw Data to Deployment", align="C", new_x="LMARGIN", new_y="NEXT")

    pdf.set_y(84)
    pdf.sub_title("Project Team Members")
    team_rows = [
        ["1", "Ahmed Mounir Abdelshafy Ahmed Sabla"],
        ["2", "Ahmed El-Sayed Ahmed Mahmoud Sabla"],
        ["3", "Ahmed Hany Mohamed Ismail El-Khouly"],
        ["4", "Ziad Magdy El-Ghonemy"],
        ["5", "Yasser Ahmed Gomaa Abdo Rawash"],
    ]
    pdf.add_table(
        ["#", "Student Name"],
        team_rows,
        [15, 175],
        font_size=9.5,
    )

    best_reg_str = sup_notes["best_regressor"]
    best_clf_str = sup_notes["best_classifier"]

    pdf.sub_title("Problem Definition, Dataset & Intended Prediction Context")
    pdf.body_text(
        f"Problem & Value: Video game studios and publishers face high financial risk when greenlighting or marketing titles. "
        f"We built a reproducible, leakage-free Machine Learning system using the public VGChartz & Metacritic archive "
        f"(Video_Games_Sales_as_at_22_Dec_2016.csv; {audit['raw_rows']:,} raw records, {audit['raw_columns']} columns; open Kaggle/GitHub educational license). "
        f"Intended Users: Game publishers, producers, and market analysts.\n"
        f"Prediction Time & Feature Availability: Predictions are made around release/launch window using pre-release and early reception metadata "
        f"(Platform, Year_of_Release, Genre, Publisher, Developer, Rating, Critic_Score, Critic_Count, User_Score, User_Count) plus engineered Game_Age and Score_Diff. "
        f"Regional sales breakdown columns (NA_Sales, EU_Sales, JP_Sales, Other_Sales) and Name are strictly dropped to prevent target leakage.\n"
        f"Tasks & Results: (1) Regression predicts Global_Sales (best 5-Fold CV RMSE: {best_reg_str}); "
        f"(2) Binary Classification predicts Is_Hit >= 0.5M ({audit['hit_rate_ge_0_5m_pct']}% positive rate; best 5-Fold CV ROC-AUC: {best_clf_str}); "
        f"(3) Unsupervised K-Means++ (k=4) segments the market strictly without target labels."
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
        f"Cleaned dataset: {audit['cleaned_rows']:,} rows; Train split: {audit['train_rows']:,} rows; Test split: {audit['test_rows']:,} rows (random_state=42, stratified). "
        f"The production ColumnTransformer + Pipeline (fit ONLY on Train) outputs {audit['transformed_feature_count']} features."
    )

    audit_rows = [
        [r["Column"], r["Dtype_Raw"], str(r["Missing_Count"]), f"{r['Missing_Pct']}%", r["Reason"][:54]]
        for r in audit["missing_summary"]
    ]
    pdf.add_table(
        ["Column", "Raw Dtype", "Missing", "Pct", "Root Cause"],
        audit_rows,
        [32, 22, 18, 16, 102],
        font_size=7.4,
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
        font_size=7.4,
    )
    pdf.body_text(
        "Key Findings (E01-E05): Median imputation is ~95x faster than KNN imputation and yields higher RF R2 (0.5101 vs 0.4175). "
        "Keeping genuine blockbuster outliers outperforms IQR clipping (RF R2 0.5101 vs 0.4807). StandardScaler improves Logistic Regression "
        "ROC-AUC (0.8403 vs 0.8305) and prevents LBFGS non-convergence. Engineered features (Game_Age & Score_Diff) boost RF R2 by +0.0477. "
        "PCA (95% variance -> 47 dims) degrades RF R2 sharply (0.2486), confirming original features should be retained for supervised models."
    )

    # =========================================================================
    # SECTION 2: MEMBER 2 - EDA, 10 Q&As & 5 INSIGHTS
    # =========================================================================
    pdf.add_page()
    pdf.section_title("2. Member 2: Exploratory Data Analysis, Q&A & Actionable Insights")
    pdf.sub_title("10 Analytical Questions & Quantitative Answers")
    for qa in eda_text["qa"]:
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 8.8)
        pdf.set_text_color(30, 58, 138)
        pdf.multi_cell(pdf.epw, 4.6, _safe_text(f"{qa['id']}: {qa['question']}"), new_x="LMARGIN", new_y="NEXT")
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "", 8.6)
        pdf.set_text_color(30, 41, 59)
        pdf.multi_cell(pdf.epw, 4.4, _safe_text(qa["answer"]), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(0.8)

    pdf.sub_title("5 Actionable Insights for Game Studios & Publishers")
    for ins in eda_text["insights"]:
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 8.8)
        pdf.set_text_color(6, 95, 70)
        pdf.multi_cell(pdf.epw, 4.6, _safe_text(f"{ins['id']} - {ins['title']}"), new_x="LMARGIN", new_y="NEXT")
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "", 8.6)
        pdf.set_text_color(30, 41, 59)
        pdf.multi_cell(pdf.epw, 4.4, _safe_text(ins["detail"]), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(0.8)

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
            "-" if "CV_Val_Score" not in r or pd.isna(r["CV_Val_Score"]) else str(r["CV_Val_Score"]),
            str(r["MAE"]),
            str(r["RMSE"]),
            str(r["R2"]),
            str(r["Train_Time_Sec"]),
            str(r["Predict_Time_Sec"]),
            str(r["Model_Size_KB"]),
        ]
        for _, r in reg_df.iterrows()
    ]
    pdf.add_table(
        ["Model", "Setting", "CV RMSE", "MAE", "RMSE", "R2", "Train(s)", "Pred(s)", "Size(KB)"],
        reg_rows,
        [36, 28, 18, 16, 16, 16, 20, 20, 20],
        font_size=7.3,
    )

    pdf.sub_title("Classification Models Comparison (Target: Is_Hit >= 0.5M)")
    clf_df = sup_comp[sup_comp["Task"] == "Classification"]
    clf_rows = [
        [
            r["Model"],
            r["Setting"],
            "-" if "CV_Val_Score" not in r or pd.isna(r["CV_Val_Score"]) else str(r["CV_Val_Score"]),
            str(r["Accuracy"]),
            str(r["Precision"]),
            str(r["Recall"]),
            str(r["F1"]),
            str(r["Specificity"]),
            str(r["ROC_AUC"]),
            str(r["Model_Size_KB"]),
        ]
        for _, r in clf_df.iterrows()
    ]
    pdf.add_table(
        ["Model", "Setting", "CV AUC", "Acc", "Prec", "Rec", "F1", "Spec", "Test AUC", "Size(KB)"],
        clf_rows,
        [32, 24, 16, 15, 15, 15, 15, 16, 20, 22],
        font_size=7.1,
    )

    pdf.body_text(f"OLS Error Explanation: {sup_notes['ols_explanation']}")
    pdf.body_text(
        f"E06 (Default vs Tuned) & E07 (Decision Tree vs AdaBoost) & CV Model Selection: 5-Fold CV tuning drastically curbs overfitting "
        f"in Decision Trees (Test R2 improves from -0.6847 to +0.1865; Classifier AUC from 0.7250 to 0.8251) and cuts tree size from 1,500 KB to 42 KB. "
        f"Strictly following validation-only selection (without peeking at test scores), 5-Fold CV selected {best_reg_str} (CV RMSE) and {best_clf_str} (CV ROC-AUC)."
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
        "compares K-Means++ against Agglomerative Hierarchical Clustering (ward, complete, average) on the same 2,500-row sample."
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
        font_size=7.4,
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
        font_size=7.4,
    )

    pdf.add_figure(FIGURES_DIR / "clustering_elbow_silhouette.png", "Figure 4.1: Elbow Method (WCSS) & Silhouette Score across k=2..8")
    pdf.add_figure(FIGURES_DIR / "clustering_dendrogram_linkage.png", "Figure 4.2: Hierarchical Ward Dendrogram & E09 Linkage Comparison")
    pdf.add_page()
    pdf.add_figure(FIGURES_DIR / "clustering_pca_2d.png", "Figure 4.3: 2D PCA Cluster Projection with Centroids")

    # =========================================================================
    # SECTION 5: MEMBER 5 - APPLICATION SCREENSHOTS & LIMITATIONS
    # =========================================================================
    pdf.section_title("5. Member 5: Streamlit Deployment, Application Screenshots & Limitations")
    pdf.body_text(
        "The system is deployed in app.py as a 4-page interactive Streamlit web application allowing non-programmers to explore EDA, "
        "select trained Regression/Classification models, run Single & Batch CSV predictions with schema validation, and inspect model comparisons."
    )
    for idx, title in [
        (1, "Figure 5.1: Streamlit Page 1 - Overview, KPIs & Interactive EDA"),
        (2, "Figure 5.2: Streamlit Page 2 - Single Game Prediction & Model Selector"),
        (3, "Figure 5.3: Streamlit Page 3 - Fault-Tolerant Batch CSV Upload & Export"),
        (4, "Figure 5.4: Streamlit Page 4 - Experiments, Dynamic Threshold & Model Comparison"),
    ]:
        pdf.add_figure(FIGURES_DIR / f"app_page_{idx}.png", title, width=172)

    pdf.sub_title("Key System Limitations")
    pdf.body_text(
        "1) Historical Coverage: The raw VGChartz/Metacritic dataset ends in December 2016; modern platforms (e.g., PS5, Switch) are treated as unseen categories via OneHotEncoder(handle_unknown='ignore').\n"
        "2) Heavy Sales Skew: Mega-hits (e.g., Wii Sports at 82.53M) create extreme positive skew, limiting Regression R2 compared to Classification ROC-AUC (~0.84).\n"
        "3) Missing Review Metadata: Over 50% of older or niche titles lack Metacritic scores, requiring median imputation."
    )

    # =========================================================================
    # SECTION 6: SOURCE-CODE REFERENCE & REPRODUCIBILITY
    # =========================================================================
    pdf.sub_title("6. Source-Code Reference & Reproducibility Commands")
    pdf.body_text(
        "Repository Modules:\n"
        "* src/config.py, src/feature_engineering.py: Shared schema, GameSchemaSanitizer, EngineeredNumericAdder, OutlierClipper, RawNumericSelector.\n"
        "* src/preprocessing.py: Data audit, leakage removal, train/test split, E01-E05, models/preprocessor.pkl.\n"
        "* eda_plots.py & src/eda_analysis.py: 8 Plotly charts, before/after comparison, 10 Q&As, 5 Insights.\n"
        "* src/supervised_models.py: 5-Fold CV tuning, E06-E07, diagnostics, saved models.\n"
        "* src/clustering_analysis.py: K-Means++ (E08), Hierarchical & Dendrogram (E09), 2D PCA, profiles.\n"
        "* app.py & src/generate_report.py: 4-page Streamlit app & PDF technical report.\n"
        "* tests/test_system.py: Automated pytest suite.\n"
        "Run Commands: `pip install -r requirements.txt` -> `python -m src.run_all` -> `pytest` -> `streamlit run app.py`."
    )

    out_pdf = RESULTS_DIR / "Video_Game_Sales_Technical_Report.pdf"
    pdf.output(str(out_pdf))
    print(f"Technical Report PDF generated successfully at: {out_pdf}")
    return out_pdf


if __name__ == "__main__":
    generate_technical_report()
