"""Member 2 (EDA & Data Analyst): Reusable interactive Plotly visualizations.

Provides all 8 mandatory Plotly charts plus Before-vs-After cleaning comparisons
for Streamlit deployment, notebooks, and technical reporting.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Consistent color palette across all dashboard visualizations
PALETTE = px.colors.qualitative.Bold


def plot_sales_over_years(df: pd.DataFrame) -> go.Figure:
    """1. Line Chart: Total Global Sales and release volume over Year_of_Release."""
    yearly = (
        df.groupby("Year_of_Release", as_index=False)
        .agg(Total_Sales=("Global_Sales", "sum"), Game_Count=("Global_Sales", "count"))
        .sort_values("Year_of_Release")
    )
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(
            x=yearly["Year_of_Release"],
            y=yearly["Total_Sales"],
            name="Total Global Sales (M)",
            mode="lines+markers",
            line=dict(color="#2563EB", width=3),
            marker=dict(size=6),
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=yearly["Year_of_Release"],
            y=yearly["Game_Count"],
            name="Titles Released",
            mode="lines",
            line=dict(color="#F59E0B", width=2, dash="dot"),
        ),
        secondary_y=True,
    )
    fig.update_layout(
        title="1. Global Video Game Sales Evolution Over Years (Line Chart)",
        xaxis_title="Year of Release",
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", y=1.12, x=0),
    )
    fig.update_yaxes(title_text="Global Sales (Millions)", secondary_y=False)
    fig.update_yaxes(title_text="Number of Titles", secondary_y=True)
    return fig


def plot_top_genres_area(df: pd.DataFrame, top_n: int = 6) -> go.Figure:
    """2. Area Chart: Sales trajectory of top genres across release years."""
    top_genres = (
        df.groupby("Genre")["Global_Sales"].sum().nlargest(top_n).index.tolist()
    )
    sub = df[df["Genre"].isin(top_genres)]
    grouped = (
        sub.groupby(["Year_of_Release", "Genre"], as_index=False)["Global_Sales"]
        .sum()
        .sort_values("Year_of_Release")
    )
    fig = px.area(
        grouped,
        x="Year_of_Release",
        y="Global_Sales",
        color="Genre",
        title=f"2. Top {top_n} Genres Sales Over Time (Area Chart)",
        labels={"Year_of_Release": "Year of Release", "Global_Sales": "Global Sales (Millions)"},
        color_discrete_sequence=PALETTE,
        template="plotly_white",
    )
    fig.update_layout(hovermode="x unified")
    return fig


def plot_distributions_histogram(df: pd.DataFrame) -> go.Figure:
    """3. Histogram: Distribution of Global Sales (capped <= 5M for clarity) & Critic Score."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Global Sales Distribution (<= 5M USD)",
            "Critic Score Distribution (0-100)",
        ),
    )
    sales_capped = df.loc[df["Global_Sales"] <= 5.0, "Global_Sales"]
    fig.add_trace(
        go.Histogram(
            x=sales_capped,
            nbinsx=40,
            name="Global Sales (M)",
            marker_color="#2563EB",
            opacity=0.85,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Histogram(
            x=df["Critic_Score"],
            nbinsx=30,
            name="Critic Score",
            marker_color="#10B981",
            opacity=0.85,
        ),
        row=1,
        col=2,
    )
    fig.update_layout(
        title="3. Distributions of Global Sales & Critic Scores (Histogram)",
        template="plotly_white",
        showlegend=False,
    )
    fig.update_xaxes(title_text="Global Sales (Millions)", row=1, col=1)
    fig.update_xaxes(title_text="Critic Score", row=1, col=2)
    fig.update_yaxes(title_text="Count", row=1, col=1)
    fig.update_yaxes(title_text="Count", row=1, col=2)
    return fig


def plot_top_platforms_or_publishers_bar(
    df: pd.DataFrame, by: str = "Platform", top_n: int = 10
) -> go.Figure:
    """4. Bar Chart: Top 10 Platforms or Publishers ranked by total Global Sales."""
    valid_by = by if by in ("Platform", "Publisher") else "Platform"
    filtered = df[df[valid_by] != "Unknown"] if valid_by == "Publisher" else df
    agg = (
        filtered.groupby(valid_by, as_index=False)
        .agg(Total_Sales=("Global_Sales", "sum"), Titles=("Global_Sales", "count"))
        .nlargest(top_n, "Total_Sales")
        .sort_values("Total_Sales", ascending=True)
    )
    fig = px.bar(
        agg,
        x="Total_Sales",
        y=valid_by,
        orientation="h",
        color="Total_Sales",
        color_continuous_scale="Blues",
        text=agg["Total_Sales"].round(1),
        hover_data=["Titles"],
        title=f"4. Top {top_n} {valid_by}s by Global Sales (Bar Chart)",
        labels={"Total_Sales": "Total Global Sales (Millions)", valid_by: valid_by},
        template="plotly_white",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(coloraxis_showscale=False)
    return fig


def plot_market_share_pie(df: pd.DataFrame, by: str = "Genre") -> go.Figure:
    """5. Pie Chart: Market share of Genres or ESRB Ratings by Global Sales."""
    col = by if by in ("Genre", "Rating") else "Genre"
    sub = df.copy()
    if col == "Rating":
        # Keep main ESRB categories and group ultra-rare ratings
        top_cats = sub[col].value_counts().nlargest(6).index
        sub[col] = np.where(sub[col].isin(top_cats), sub[col], "Other")

    agg = sub.groupby(col, as_index=False)["Global_Sales"].sum()
    fig = px.pie(
        agg,
        names=col,
        values="Global_Sales",
        hole=0.38,
        title=f"5. Global Sales Market Share by {col} (Pie Chart)",
        color_discrete_sequence=PALETTE,
        template="plotly_white",
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    return fig


def plot_genre_boxplot(df: pd.DataFrame, metric: str = "Critic_Score") -> go.Figure:
    """6. Box Plot: Distribution of Critic Scores or Global Sales per Genre (Outlier Analysis)."""
    col = metric if metric in ("Critic_Score", "User_Score", "Global_Sales") else "Critic_Score"
    plot_df = df.copy()
    title_suffix = "Critic Score" if col == "Critic_Score" else ("User Score" if col == "User_Score" else "Global Sales (Log Scale)")
    fig = px.box(
        plot_df,
        x="Genre",
        y=col,
        color="Genre",
        title=f"6. {title_suffix} Distribution & Outliers by Genre (Box Plot)",
        labels={col: title_suffix, "Genre": "Game Genre"},
        color_discrete_sequence=PALETTE,
        template="plotly_white",
    )
    if col == "Global_Sales":
        fig.update_yaxes(type="log", title_text="Global Sales (Millions, Log Scale)")
    fig.update_layout(showlegend=False, xaxis_tickangle=-30)
    return fig


def plot_critic_vs_sales_scatter(df: pd.DataFrame) -> go.Figure:
    """7. Scatter Plot: Relationship between Critic Score and Global Sales."""
    # Sample up to 3,500 titles deterministically for smooth browser interactivity while keeping top hits
    top_hits = df.nlargest(200, "Global_Sales")
    rest = df.drop(top_hits.index).sample(n=min(3000, len(df) - len(top_hits)), random_state=42)
    sample_df = pd.concat([top_hits, rest], axis=0).copy()
    sample_df["Hit_Status"] = sample_df["Is_Hit"].map({1: "Hit (>= 0.5M)", 0: "Non-Hit (< 0.5M)"})

    fig = px.scatter(
        sample_df,
        x="Critic_Score",
        y="Global_Sales",
        color="Hit_Status",
        hover_data=["Platform", "Genre", "Year_of_Release"],
        opacity=0.65,
        title="7. Critic Score vs Global Sales Relationship (Scatter Plot)",
        labels={"Critic_Score": "Critic Score (0-100)", "Global_Sales": "Global Sales (Millions)"},
        color_discrete_map={"Hit (>= 0.5M)": "#10B981", "Non-Hit (< 0.5M)": "#64748B"},
        template="plotly_white",
    )
    fig.update_yaxes(range=[0, 25])
    return fig


def plot_critic_vs_user_bubble(df: pd.DataFrame) -> go.Figure:
    """8. Bubble Chart: Critic Score vs User Score with bubble size proportional to Global Sales."""
    # Focus on top 400 commercial games for clear readable bubbles
    top_df = df.nlargest(400, "Global_Sales").copy()
    fig = px.scatter(
        top_df,
        x="Critic_Score",
        y="User_Score",
        size="Global_Sales",
        color="Genre",
        hover_data=["Platform", "Publisher", "Year_of_Release", "Global_Sales"],
        size_max=45,
        opacity=0.72,
        title="8. Critic Score vs User Score (Bubble Size = Global Sales, Top 400 Titles)",
        labels={"Critic_Score": "Critic Score (0-100)", "User_Score": "User Score (0-10)"},
        color_discrete_sequence=PALETTE,
        template="plotly_white",
    )
    # Reference diagonal line where Critic_Score / 10 == User_Score
    fig.add_trace(
        go.Scatter(
            x=[20, 100],
            y=[2, 10],
            mode="lines",
            name="Equal Rating Line",
            line=dict(color="black", dash="dash", width=1.5),
        )
    )
    return fig


def plot_before_after_cleaning(raw_df: pd.DataFrame, cleaned_df: pd.DataFrame) -> go.Figure:
    """Before vs After Cleaning Comparison: Missingness & Score Distributions."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Critic Score: Raw (Non-Null) vs After Cleaning",
            "Missing Values Count: Raw vs Cleaned Dataset",
        ),
    )

    raw_critic = pd.to_numeric(raw_df["Critic_Score"], errors="coerce").dropna()
    fig.add_trace(
        go.Histogram(
            x=raw_critic,
            nbinsx=25,
            name="Raw Critic Score",
            marker_color="#94A3B8",
            opacity=0.65,
            histnorm="probability density",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Histogram(
            x=cleaned_df["Critic_Score"],
            nbinsx=25,
            name="Cleaned (Imputed) Critic Score",
            marker_color="#2563EB",
            opacity=0.55,
            histnorm="probability density",
        ),
        row=1,
        col=1,
    )

    # Compare missing counts on shared feature columns
    cols_to_check = ["Year_of_Release", "Publisher", "Critic_Score", "User_Score", "Developer", "Rating"]
    raw_for_missing = raw_df.copy()
    raw_for_missing["User_Score"] = pd.to_numeric(raw_for_missing["User_Score"], errors="coerce")
    raw_miss = [int(raw_for_missing[c].isna().sum()) for c in cols_to_check]
    clean_miss = [int(cleaned_df[c].isna().sum()) for c in cols_to_check]

    fig.add_trace(
        go.Bar(x=cols_to_check, y=raw_miss, name="Before Cleaning (Missing + 'tbd')", marker_color="#EF4444"),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Bar(x=cols_to_check, y=clean_miss, name="After Cleaning", marker_color="#10B981"),
        row=1,
        col=2,
    )

    fig.update_layout(
        title="Before vs After Member 1 Cleaning & Imputation Comparison",
        barmode="group",
        template="plotly_white",
        legend=dict(orientation="h", y=1.15, x=0),
    )
    fig.update_xaxes(title_text="Critic Score", row=1, col=1)
    fig.update_yaxes(title_text="Density", row=1, col=1)
    fig.update_yaxes(title_text="Missing Row Count", row=1, col=2)
    return fig
