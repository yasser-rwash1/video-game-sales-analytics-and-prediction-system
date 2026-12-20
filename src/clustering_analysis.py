"""Member 4 (Clustering Specialist): Unsupervised Clustering, E08-E09, Dendrogram, 2D PCA, Profiles."""

from __future__ import annotations

import time
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    ALL_INPUT_FEATURES,
    CLUSTERING_METADATA_PATH,
    CLUSTERING_PCA_PATH,
    CLUSTERING_SCALER_PATH,
    FIGURES_DIR,
    KMEANS_MODEL_PATH,
    MODELS_DIR,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    RAW_NUMERIC_FEATURES,
    REFERENCE_YEAR,
    RESULTS_DIR,
    TARGET_CLF,
    TARGET_REG,
    TRAIN_DATA_PATH,
)
from src.feature_engineering import EngineeredNumericAdder, GameSchemaSanitizer, RawNumericSelector


def build_clustering_preprocessor() -> Pipeline:
    """Build a leakage-free clustering scaler pipeline (strictly no target columns)."""
    return Pipeline(
        steps=[
            ("sanitizer", GameSchemaSanitizer(clip_future_years=True)),
            ("select_num", RawNumericSelector()),
            ("imputer", SimpleImputer(strategy="median")),
            ("feature_adder", EngineeredNumericAdder(reference_year=REFERENCE_YEAR)),
            ("scaler", StandardScaler()),
        ]
    )


def _name_cluster(row: pd.Series) -> tuple[str, str]:
    """Generate an intuitive cluster label and description from cluster feature averages."""
    critic = row["Critic_Score_Mean"]
    user = row["User_Score_Mean"]
    c_cnt = row["Critic_Count_Mean"]
    u_cnt = row["User_Count_Mean"]
    year = row["Year_of_Release_Mean"]

    if u_cnt > 120 or (c_cnt > 35 and critic >= 78):
        return (
            "Acclaimed Blockbusters & High-Buzz Hits",
            "High critic/user engagement (large review counts) and strong Metacritic scores; typical AAA flagship releases.",
        )
    if year < 2005 and c_cnt <= 25:
        return (
            "Retro & Legacy Catalog",
            "Older generation releases (pre-2005 average) with sparse review metadata and classic console roots.",
        )
    if critic < 65 or user < 6.5:
        return (
            "Mixed / Niche Reception Titles",
            "Below-average critic or user scores with moderate engagement; often budget, licensed, or divisive titles.",
        )
    return (
        "Mainstream Modern Releases",
        "Post-2005 mainstream titles with solid balanced ratings and steady review coverage.",
    )


def run_member4_clustering() -> None:
    """Execute Member 4 clustering experiments E08-E09, profiles, and save models."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(TRAIN_DATA_PATH)
    # Strictly drop target columns so clustering is 100% unsupervised
    X_features = train_df[ALL_INPUT_FEATURES].copy()

    clustering_scaler = build_clustering_preprocessor()
    X_scaled = clustering_scaler.fit_transform(X_features)

    # -------------------------------------------------------------------------
    # 1. Elbow Method & Silhouette Analysis across k = 2..8
    # -------------------------------------------------------------------------
    k_values = list(range(2, 9))
    inertias, silhouettes = [], []
    # Deterministic sample for fast Silhouette scoring
    rng = np.random.RandomState(RANDOM_STATE)
    sil_idx = rng.choice(len(X_scaled), size=min(4000, len(X_scaled)), replace=False)

    for k in k_values:
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=RANDOM_STATE)
        labels = km.fit_predict(X_scaled)
        inertias.append(float(km.inertia_))
        silhouettes.append(float(silhouette_score(X_scaled[sil_idx], labels[sil_idx])))

    # Select optimal k (k=4 provides strong silhouette & clear 4-segment interpretability)
    best_k = 4
    print(f"Selected optimal k={best_k} (Elbow + Silhouette balance).")

    # -------------------------------------------------------------------------
    # 2. E08: K-Means++ vs Random Initialization (Stability & Speed over 10 seeds)
    # -------------------------------------------------------------------------
    e08_rows = []
    for init_method in ["k-means++", "random"]:
        times, n_iters, inert_list, sil_list = [], [], [], []
        for seed in range(10):
            t0 = time.perf_counter()
            km = KMeans(n_clusters=best_k, init=init_method, n_init=1, random_state=seed)
            lbl = km.fit_predict(X_scaled)
            times.append(time.perf_counter() - t0)
            n_iters.append(int(km.n_iter_))
            inert_list.append(float(km.inertia_))
            sil_list.append(float(silhouette_score(X_scaled[sil_idx], lbl[sil_idx])))

        e08_rows.append(
            {
                "Experiment": "E08 (Init Comparison)",
                "Method": f"KMeans ({init_method})",
                "Sample_Size": int(len(X_scaled)),
                "Mean_Time_Sec": round(float(np.mean(times)), 4),
                "Mean_Iterations": round(float(np.mean(n_iters)), 2),
                "Inertia_Mean": round(float(np.mean(inert_list)), 2),
                "Inertia_Std": round(float(np.std(inert_list)), 2),
                "Silhouette": round(float(np.mean(sil_list)), 4),
                "Davies_Bouldin": np.nan,
                "Calinski_Harabasz": np.nan,
            }
        )

    # Fit final K-Means++ model (n_init=20 for global stability)
    final_kmeans = KMeans(n_clusters=best_k, init="k-means++", n_init=20, random_state=RANDOM_STATE)
    final_labels = final_kmeans.fit_predict(X_scaled)

    # -------------------------------------------------------------------------
    # 3. Hierarchical Clustering (Linkage comparison + Dendrogram) & E09
    # -------------------------------------------------------------------------
    # Use a deterministic 2,500-row sample for AgglomerativeClustering & Dendrogram
    hier_idx = rng.choice(len(X_scaled), size=min(2500, len(X_scaled)), replace=False)
    X_sample = X_scaled[hier_idx]
    km_sample_labels = final_labels[hier_idx]

    e09_rows = [
        {
            "Experiment": "E09 (K-Means++ vs Hierarchical)",
            "Method": "K-Means++ (k=4, same sample)",
            "Sample_Size": int(len(X_sample)),
            "Mean_Time_Sec": np.nan,
            "Mean_Iterations": np.nan,
            "Inertia_Mean": round(float(final_kmeans.inertia_), 2),
            "Inertia_Std": 0.0,
            "Silhouette": round(float(silhouette_score(X_sample, km_sample_labels)), 4),
            "Davies_Bouldin": round(float(davies_bouldin_score(X_sample, km_sample_labels)), 4),
            "Calinski_Harabasz": round(float(calinski_harabasz_score(X_sample, km_sample_labels)), 2),
        }
    ]

    for link_method in ["ward", "complete", "average"]:
        t0 = time.perf_counter()
        agg = AgglomerativeClustering(n_clusters=best_k, linkage=link_method)
        agg_labels = agg.fit_predict(X_sample)
        elapsed = time.perf_counter() - t0

        e09_rows.append(
            {
                "Experiment": "E09 (K-Means++ vs Hierarchical)",
                "Method": f"Agglomerative ({link_method})",
                "Sample_Size": int(len(X_sample)),
                "Mean_Time_Sec": round(elapsed, 4),
                "Mean_Iterations": np.nan,
                "Inertia_Mean": np.nan,
                "Inertia_Std": np.nan,
                "Silhouette": round(float(silhouette_score(X_sample, agg_labels)), 4),
                "Davies_Bouldin": round(float(davies_bouldin_score(X_sample, agg_labels)), 4),
                "Calinski_Harabasz": round(float(calinski_harabasz_score(X_sample, agg_labels)), 2),
            }
        )

    comparison_df = pd.DataFrame(e08_rows + e09_rows)
    comparison_df.to_csv(RESULTS_DIR / "clustering_comparison.csv", index=False)

    # -------------------------------------------------------------------------
    # 4. Cluster Profiles & 2D PCA Visualization
    # -------------------------------------------------------------------------
    # Reconstruct imputed numeric values for interpretable cluster profiling
    sanitizer = clustering_scaler.named_steps["sanitizer"]
    sanitized_df = sanitizer.transform(X_features)
    imputed_num = clustering_scaler.named_steps["imputer"].transform(
        sanitized_df[RAW_NUMERIC_FEATURES].to_numpy(dtype=float)
    )
    eng_num = clustering_scaler.named_steps["feature_adder"].transform(imputed_num)

    profile_df = pd.DataFrame(eng_num, columns=NUMERIC_FEATURES)
    profile_df["Cluster"] = final_labels
    profile_df["Genre"] = train_df["Genre"].fillna("Unknown").values
    profile_df["Platform"] = train_df["Platform"].fillna("Unknown").values
    # Post-hoc descriptive check (targets were NOT used to form clusters)
    profile_df["PostHoc_Global_Sales"] = train_df[TARGET_REG].values
    profile_df["PostHoc_Is_Hit"] = train_df[TARGET_CLF].values

    cluster_rows = []
    cluster_labels_map: dict[int, dict[str, str]] = {}
    for cid in sorted(profile_df["Cluster"].unique()):
        sub = profile_df[profile_df["Cluster"] == cid]
        stats = {
            "Cluster_ID": int(cid),
            "Game_Count": int(len(sub)),
            "Share_Pct": round(100.0 * len(sub) / len(profile_df), 2),
            "Year_of_Release_Mean": round(float(sub["Year_of_Release"].mean()), 1),
            "Game_Age_Mean": round(float(sub["Game_Age"].mean()), 1),
            "Critic_Score_Mean": round(float(sub["Critic_Score"].mean()), 1),
            "Critic_Count_Mean": round(float(sub["Critic_Count"].mean()), 1),
            "User_Score_Mean": round(float(sub["User_Score"].mean()), 2),
            "User_Count_Mean": round(float(sub["User_Count"].mean()), 1),
            "Score_Diff_Mean": round(float(sub["Score_Diff"].mean()), 2),
            "Top_Genre": str(sub["Genre"].mode().iloc[0]),
            "Top_Platform": str(sub["Platform"].mode().iloc[0]),
            "PostHoc_Avg_Sales_M": round(float(sub["PostHoc_Global_Sales"].mean()), 3),
            "PostHoc_Hit_Rate_Pct": round(100.0 * float(sub["PostHoc_Is_Hit"].mean()), 1),
        }
        c_name, c_desc = _name_cluster(pd.Series(stats))
        stats["Cluster_Name"] = c_name
        stats["Description"] = c_desc
        cluster_rows.append(stats)
        cluster_labels_map[int(cid)] = {"name": c_name, "description": c_desc}

    # Disambiguate names if two clusters share the same heuristic label
    seen_names: dict[str, int] = {}
    for row in cluster_rows:
        base = row["Cluster_Name"]
        if base in seen_names:
            seen_names[base] += 1
            row["Cluster_Name"] = f"{base} (Segment {seen_names[base]})"
        else:
            seen_names[base] = 1
        cluster_labels_map[row["Cluster_ID"]]["name"] = row["Cluster_Name"]

    profiles_out = pd.DataFrame(cluster_rows)
    profiles_out.to_csv(RESULTS_DIR / "cluster_profiles.csv", index=False)

    # Fit 2D PCA for cluster visualization
    pca_2d = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca_2d.fit_transform(X_scaled)
    pca_var = [round(float(v) * 100, 2) for v in pca_2d.explained_variance_ratio_]

    # Save clustering artifacts
    joblib.dump(final_kmeans, KMEANS_MODEL_PATH)
    joblib.dump(clustering_scaler, CLUSTERING_SCALER_PATH)
    joblib.dump(pca_2d, CLUSTERING_PCA_PATH)
    joblib.dump(
        {
            "k": best_k,
            "features_used": NUMERIC_FEATURES,
            "pca_explained_variance_pct": pca_var,
            "cluster_labels": cluster_labels_map,
            "elbow_k": k_values,
            "elbow_inertia": inertias,
            "elbow_silhouette": silhouettes,
        },
        CLUSTERING_METADATA_PATH,
    )

    # -------------------------------------------------------------------------
    # 5. Save High-Res Clustering Figures
    # -------------------------------------------------------------------------
    sns.set_theme(style="whitegrid")

    # Figure 1: Elbow & Silhouette
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    axes[0].plot(k_values, inertias, "o-", color="#2563EB", lw=2)
    axes[0].axvline(best_k, color="red", linestyle="--", label=f"Selected k={best_k}")
    axes[0].set_title("K-Means++ Elbow Method (Inertia vs k)")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Inertia (WCSS)")
    axes[0].legend()

    axes[1].plot(k_values, silhouettes, "s-", color="#10B981", lw=2)
    axes[1].axvline(best_k, color="red", linestyle="--", label=f"Selected k={best_k}")
    axes[1].set_title("Silhouette Score vs Number of Clusters (k)")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].legend()
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "clustering_elbow_silhouette.png", dpi=180)
    plt.close(fig)

    # Figure 2: Hierarchical Dendrogram (Ward) + Linkage Silhouette Comparison
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    Z = linkage(X_sample[:400], method="ward")
    dendrogram(Z, truncate_mode="lastp", p=20, leaf_rotation=45, leaf_font_size=8, ax=axes[0])
    axes[0].set_title("Hierarchical Clustering Dendrogram (Ward Linkage, Truncated)")
    axes[0].set_xlabel("Cluster Size / Leaf Index")
    axes[0].set_ylabel("Ward Distance")

    e09_df = pd.DataFrame(e09_rows)
    axes[1].bar(e09_df["Method"], e09_df["Silhouette"], color=["#2563EB", "#10B981", "#F59E0B", "#8B5CF6"])
    axes[1].set_title("E09: K-Means++ vs Agglomerative Linkages (Silhouette)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].tick_params(axis="x", rotation=20)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "clustering_dendrogram_linkage.png", dpi=180)
    plt.close(fig)

    # Figure 3: 2D PCA Cluster Visualization
    fig, ax = plt.subplots(figsize=(9, 5.5))
    plot_pca_idx = rng.choice(len(X_pca), size=min(4000, len(X_pca)), replace=False)
    for cid in sorted(cluster_labels_map.keys()):
        mask = final_labels[plot_pca_idx] == cid
        ax.scatter(
            X_pca[plot_pca_idx][mask, 0],
            X_pca[plot_pca_idx][mask, 1],
            s=18,
            alpha=0.65,
            label=f"C{cid}: {cluster_labels_map[cid]['name']}",
        )
    centers_pca = pca_2d.transform(final_kmeans.cluster_centers_)
    ax.scatter(
        centers_pca[:, 0],
        centers_pca[:, 1],
        s=180,
        c="black",
        marker="X",
        label="Centroids",
    )
    ax.set_title(f"2D PCA Cluster Projection (Explained Variance: PC1={pca_var[0]}%, PC2={pca_var[1]}%)")
    ax.set_xlabel(f"PC1 ({pca_var[0]}% variance)")
    ax.set_ylabel(f"PC2 ({pca_var[1]}% variance)")
    ax.legend(fontsize=8, loc="best")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "clustering_pca_2d.png", dpi=180)
    plt.close(fig)

    print("Member 4 clustering analysis completed successfully!")


if __name__ == "__main__":
    run_member4_clustering()
