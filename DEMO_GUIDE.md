# Live Committee Demo Guide

Use this checklist when demonstrating the **Video Game Sales Analytics & Prediction System** live in front of the evaluation committee.

## 1. Start the Application
```bash
streamlit run app.py
```

## 2. Walkthrough Across All 4 Pages

1. **Page 1 — Overview & EDA**:
   - Highlight the KPI strip (`16,719` raw rows -> `16,716` cleaned rows, `2,425` `'tbd'` strings resolved, `23.96%` Hit rate).
   - Showcase the **8 interactive Plotly charts** (hovering over peak years 2008-2009, switching Top 10 `Platform` vs `Publisher`, `Genre` vs `Rating`, and Bubble Chart).
   - Open the **Before vs After Cleaning** tab to demonstrate Member 1's imputation preservation and zero remaining missing values.
   - Reference the **10 Q&As** and **5 Actionable Insights**.

2. **Page 2 — Single Prediction**:
   - Test a blockbuster profile (e.g., `PS4`, `Action`, `2016`, `Take-Two Interactive`, `Critic_Score=90`, `User_Score=8.5`, `Critic_Count=70`, `User_Count=2500`).
   - Show that `Game_Age` (`10 yrs`) and `Score_Diff` (`+5.0`) are computed live, returning `Predicted_Global_Sales_M`, `HIT` probability, and **Cluster #** + **2D PCA location**.
   - Adjust the **Hit Decision Threshold** slider to show threshold sensitivity live.

3. **Page 3 — Batch Prediction (CSV Upload)**:
   - Click **"Load Committee Demo CSV (demo_test_games.csv)"** (or upload `data/demo_test_games.csv`).
   - Point out that `demo_test_games.csv` deliberately contains:
     - Shuffled column order + extra `Name` column
     - Missing numeric and categorical values (`Retro Arcade Classics`)
     - `'tbd'` in `User_Score` (`Indie Quest Odyssey`)
     - Unseen platforms (`PS5`, `Switch2`) and unseen publisher (`IndieNova Studios`)
   - Confirm **0 Errors / Crashes** and click **"Download Predictions as CSV"**.

4. **Page 4 — Model Comparison**:
   - Present **E01–E05** (Preprocessing trade-offs), **E06–E07** (Default vs Tuned & Decision Tree vs AdaBoost), **E08–E09** (K-Means++ vs Random & Hierarchical Linkages), and all diagnostic figures (`Predicted vs Actual`, `Residuals`, `Tree Depth Overfitting`, `ROC & Threshold Curves`, `Dendrogram`, `2D PCA`).
