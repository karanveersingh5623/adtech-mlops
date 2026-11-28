from pathlib import Path
import pandas as pd

def calculate_streaming_ctr(
    csv_path: Path,
    chunk_size: int = 1000,
) -> float:

    total_impressions = 0
    total_clicks = 0

    for chunk in pd.read_csv(csv_path, chunksize=chunk_size):

        if not chunk["clicked"].isin([0, 1]).all():
            raise ValueError("Invalid clicked labels")

        chunk_impressions = len(chunk)
        chunk_clicks = chunk["clicked"].sum()
        total_impressions += chunk_impressions
        total_clicks += chunk_clicks

    if total_impressions == 0:
        raise ValueError("CSV contains no impressions")

    ctr = (total_clicks / total_impressions) * 100

    print("Total Impressions:", total_impressions)
    print("Total_Clicks:", total_clicks)

    return float(ctr)


def calculate_category_ctr(
    csv_path: Path,
    chunk_size: int = 1000,
) -> dict:
    category_totals = {}

    for chunk in pd.read_csv(csv_path, chunksize=chunk_size):
        chunk_summary = chunk.groupby("ad_category")["clicked"].agg(
            impressions="size",
            clicks="sum",
        )

        for category, row in chunk_summary.iterrows():
            if category not in category_totals:
                category_totals[category] = {
                    "impressions": 0,
                    "clicks": 0,
                }

            category_totals[category]["impressions"] += int(row["impressions"])

            category_totals[category]["clicks"] += int(row["clicks"])

    for category, values in category_totals.items():
        values["ctr"] = round((values["clicks"] / values["impressions"]) * 100, 2)

    return category_totals

def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    csv_path = project_root / "data" / "ad_impressions.csv"

    ctr = calculate_streaming_ctr(csv_path, chunk_size=100)

    print(f"Overall CTR: {ctr:.2f}%")

    category_results = calculate_category_ctr(csv_path)
    
    for category, values in category_results.items():
        print(category, values)


if __name__ == "__main__":
    main()

