# Member 2: EDA Analytical Q&A & Actionable Insights

## 10 Analytical Questions

### Q01: Which platform and genre generated the highest total global sales?
PS2 leads all platforms with 1,255.64M units sold globally, followed by X360 (971.63M) and PS3 (939.42M). By genre, Action dominates with 1,745.27M units (19.6% of all global sales).

### Q02: What were the Golden Years of the video game market?
The market peaked in 2007 with 704.68M units sold. The 6-year golden era from 2006 to 2011 (Wii, Xbox 360, PS3, DS generation) generated 41.0% of cumulative historical industry sales.

### Q03: Do critics rate games higher than users, or vice versa?
On paired non-null reviews (scale 0-100), users score slightly higher on average (71.82) than critics (70.25), with mean Score_Diff = -1.57. Users rated the game higher than critics in 55.1% of reviewed titles.

### Q04: How concentrated are global sales among top publishers?
Nintendo is the #1 publisher with 1,788.81M total sales (averaging 2.53M per title). The top 5 publishers account for 52.9% of total global sales across all 581 publishers.

### Q05: What is the overall Hit rate (>= 0.5M sales), and which genre converts best?
Only 24.0% of all titles reach the 0.5M Hit threshold. Platform achieves the highest Hit conversion rate (35.1%), whereas Adventure has the lowest (7.4%).

### Q06: How do ESRB age ratings impact total sales and per-title revenue?
Rating 'E' (Everyone) captures the largest total volume (2,436.89M), while 'AO' achieves the highest average sales per release (1.95M/game).

### Q07: Which review metrics correlate most strongly with Global_Sales?
Review volume and critic reception correlate far better than raw user rating: Critic_Count (r=0.289) and User_Count (r=0.263) lead, followed by Critic_Score (r=0.237), while User_Score has weak linear correlation (r=0.089).

### Q08: How are global sales distributed across major world regions?
North America leads with 49.4% of global sales, followed by Europe (27.2%) and Japan (14.5%). (Note: regional columns were removed before ML training to prevent target leakage.)

### Q09: How strongly does a Critic_Score >= 80 separate Hit games from Non-Hits?
Games scoring Critic_Score >= 80 achieve a 59.7% Hit rate compared to 24.0% overall. Median Critic_Score is 71.0 for Hits vs 71.0 for Non-Hits.

### Q10: What changed quantitatively Before vs After Member 1's cleaning & imputation?
Member 1 converted 2,425 'tbd' strings in User_Score to NaN, removed 2 malformed rows & 1 duplicate key, and imputed missing values using Train medians/modes. Critic_Score mean shifted minimally from 68.97 (std 13.94) to 70.01 (std 9.78) while reducing total missing cells to 0.


## 5 Actionable Business Insights

- **I01 — Prioritize Metacritic >= 80 Polish Over Rush-to-Market**: Titles achieving Critic_Score >= 80 convert to commercial Hits (>=0.5M) at 59.7%—more than double the industry baseline (24.0%). Polishing core gameplay before launch strongly drives ROI.

- **I02 — Focus High-Budget Releases on Platform, Shooter, and Sports**: Platform (35.1% hit rate) and Action/Shooter franchises capture top volume, whereas Adventure (7.4% hit rate) requires tight budget discipline.

- **I03 — Leverage Engagement Volume (Critic_Count & User_Count) as Early Traction Signals**: Critic_Count (r=0.29) and User_Count (r=0.26) correlate more strongly with sales than User_Score (r=0.09). Broad press coverage and community buzz are crucial sales multipliers.

- **I04 — Target E and M Ratings Strategically for Broad vs High-Yield Segments**: Family-friendly 'E' titles command the largest cumulative volume (2,437M), while 'AO' games earn the highest average per-title sales (1.95M).

- **I05 — Account for Long-Tail Skew in Forecasting & Portfolio Sizing**: Because 76.0% of games sell under 0.5M (median 0.17M vs max 82.53M), publishers should pair regression revenue estimates with Hit-probability classification for greenlighting.
