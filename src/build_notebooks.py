"""Generate clean, self-contained Jupyter Notebooks in notebooks/ for Members 1-4."""

from __future__ import annotations

import nbformat as nbf

from src.config import NOTEBOOKS_DIR


def _make_nb(cells: list[tuple[str, str]]) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb["cells"] = [
        nbf.v4.new_markdown_cell(src) if ctype == "md" else nbf.v4.new_code_cell(src)
        for ctype, src in cells
    ]
    return nb


def build_all_notebooks() -> None:
    """Create 4 organized role notebooks in notebooks/."""
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)

    # Notebook 1: Member 1
    nb1 = _make_nb(
        [
            ("md", "# Member 1: Preprocessing & Data Engineering\nData Audit, Leakage Removal, Feature Engineering (`Game_Age`, `Score_Diff`), Experiments `E01-E05`, and Pipeline Export."),
            ("code", "import sys\nsys.path.append('..')\nimport json\nimport pandas as pd\nfrom src.preprocessing import run_member1_pipeline"),
            ("code", "# Execute full preprocessing workflow (safe to re-run)\nrun_member1_pipeline()"),
            ("code", "with open('../results/data_audit.json') as f:\n    audit = json.load(f)\nprint('Raw shape:', audit['raw_rows'], 'x', audit['raw_columns'])\nprint('User_Score tbd count:', audit['user_score_tbd_count'])\npd.read_csv('../results/preprocessing_experiments.csv')"),
        ]
    )
    nbf.write(nb1, NOTEBOOKS_DIR / "01_preprocessing_data_engineer.ipynb")

    # Notebook 2: Member 2
    nb2 = _make_nb(
        [
            ("md", "# Member 2: Exploratory Data Analysis & Interactive Plots\n10 Analytical Q&As, 5 Actionable Insights, 8 Mandatory Plotly Charts, and Before/After Cleaning Comparison."),
            ("code", "import sys\nsys.path.append('..')\nimport pandas as pd\nimport eda_plots\nfrom src.eda_analysis import generate_eda_qa_and_insights\n\nraw_df = pd.read_csv('../data/Video_Games_Sales_as_at_22_Dec_2016.csv')\nclean_df = pd.read_csv('../data/cleaned_games_for_eda.csv')"),
            ("code", "# Display all 8 mandatory Plotly figures\neda_plots.plot_sales_over_years(clean_df).show()\neda_plots.plot_top_genres_area(clean_df).show()\neda_plots.plot_distributions_histogram(clean_df).show()\neda_plots.plot_top_platforms_or_publishers_bar(clean_df, by='Platform').show()"),
            ("code", "eda_plots.plot_market_share_pie(clean_df, by='Genre').show()\neda_plots.plot_genre_boxplot(clean_df, metric='Critic_Score').show()\neda_plots.plot_critic_vs_sales_scatter(clean_df).show()\neda_plots.plot_critic_vs_user_bubble(clean_df).show()\neda_plots.plot_before_after_cleaning(raw_df, clean_df).show()"),
        ]
    )
    nbf.write(nb2, NOTEBOOKS_DIR / "02_eda_data_analyst.ipynb")

    # Notebook 3: Member 3
    nb3 = _make_nb(
        [
            ("md", "# Member 3: Supervised Machine Learning\n5-Fold CV Tuning, Regression (`LinearRegression`, `DecisionTreeRegressor`, `AdaBoostRegressor`), Classification (`LogisticRegression`, `DecisionTreeClassifier`, `AdaBoostClassifier`), and Experiments `E06-E07`."),
            ("code", "import sys\nsys.path.append('..')\nimport pandas as pd\nfrom src.supervised_models import run_member3_supervised"),
            ("code", "run_member3_supervised()\npd.read_csv('../results/supervised_comparison.csv')"),
            ("code", "pd.read_csv('../results/supervised_experiments.csv')"),
        ]
    )
    nbf.write(nb3, NOTEBOOKS_DIR / "03_supervised_ml_engineer.ipynb")

    # Notebook 4: Member 4
    nb4 = _make_nb(
        [
            ("md", "# Member 4: Unsupervised Clustering Specialist\nK-Means++ (`E08`), Hierarchical Agglomerative Clustering & Dendrogram (`E09`), Cluster Profiles, and 2D PCA Visualization (Strictly No Target Columns)."),
            ("code", "import sys\nsys.path.append('..')\nimport pandas as pd\nfrom src.clustering_analysis import run_member4_clustering"),
            ("code", "run_member4_clustering()\npd.read_csv('../results/clustering_comparison.csv')"),
            ("code", "pd.read_csv('../results/cluster_profiles.csv')"),
        ]
    )
    nbf.write(nb4, NOTEBOOKS_DIR / "04_clustering_specialist.ipynb")
    print("Generated 4 notebooks in notebooks/ successfully!")


if __name__ == "__main__":
    build_all_notebooks()
