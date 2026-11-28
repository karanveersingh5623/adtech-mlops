"""Day 1 exercise: explore generated ad impressions.

Run after installing pandas: python3 explore_data.py
"""

import pandas as pd
from pathlib import Path


def main() -> None:
    project_root = Path(__file__).resolve().parent

    print("project root", project_root)
    csv_path = project_root / "data" / "ad_impressions.csv"



    df = pd.read_csv(csv_path)
    print("Shape:", df.shape)
    print("First rows:\n", df.head())
    print("Click labels:\n", df["clicked"].value_counts())

    # TODO (you): calculate click-through rate (CTR) as a percentage.
    # Hint: clicked is a column containing only 0 and 1.


    ctr = (df["clicked"].sum() / len(df)) * 100

    print(f"{ctr:.2f}%")

    device_clicked = df.groupby("device")["clicked"]
    device_clicked.size()
    device_clicked.sum()
    device_clicked.mean()

    summary_df = pd.DataFrame({
        "impressions": device_clicked.size(),
        "clicks": device_clicked.sum(),
        "CTR (%)": (device_clicked.mean() * 100).round(2),
    })

    print(summary_df)

    summary_ad = df.groupby("ad_category")["clicked"].agg(
        impressions="size",
        clicks="sum",
        ctr_rate="mean",
    )

    summary_ad["CTR (%)"] = (summary_ad["ctr_rate"] * 100).round(2)
    summary_ad = summary_ad.drop(columns=["ctr_rate"])

    print(summary_ad)

    is_clicked = df["clicked"] == 1
    clicked_df = df[is_clicked]
    print(clicked_df)

    con_1 = df["device"] == "mobile"
    con_2 = df["ad_category"] == "travel"

    df_impressions_cust = df[con_1 & con_2]
    print (df_impressions_cust)

    df_ctr_hr = df.groupby("hour")["clicked"].agg(
        impressions="size",
        clicks="sum",
        ctr_rate="mean",
    )

    top_5 = df_ctr_hr.sort_values(by="ctr_rate", ascending=False).head(5)
    print(top_5)


    df["event_time"] = pd.to_datetime(df["event_time"])
    print(df["event_time"].head())


if __name__ == "__main__":
    main()
