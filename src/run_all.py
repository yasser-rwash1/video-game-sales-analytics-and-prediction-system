"""Master orchestration script to reproduce all 5 team members' deliverables."""

from src.clustering_analysis import run_member4_clustering
from src.eda_analysis import generate_eda_qa_and_insights
from src.generate_report import generate_technical_report
from src.preprocessing import run_member1_pipeline
from src.supervised_models import run_member3_supervised


def main() -> None:
    print("=== Step 1/5: Member 1 - Preprocessing & E01-E05 ===")
    run_member1_pipeline()
    print("=== Step 2/5: Member 2 - EDA Q&A, Insights & Static Figures ===")
    generate_eda_qa_and_insights()
    print("=== Step 3/5: Member 3 - Supervised ML & E06-E07 ===")
    run_member3_supervised()
    print("=== Step 4/5: Member 4 - Clustering & E08-E09 ===")
    run_member4_clustering()
    print("=== Step 5/5: Member 5 - Technical Report PDF ===")
    generate_technical_report()
    print("=== All 5 stages completed successfully! ===")


if __name__ == "__main__":
    main()
