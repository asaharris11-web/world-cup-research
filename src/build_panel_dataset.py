from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRENDS_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "google_trends_2026_update"
    / "host"
)
CHARACTERISTICS_PATH = (
    PROJECT_ROOT / "data" / "processed" / "metro_characteristics_clean.csv"
)
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "world_cup_panel.csv"


def main():
    trend_files = sorted(TRENDS_DIR.glob("*_weekly.csv"))

    if not trend_files:
        raise FileNotFoundError(
            f"No weekly CSV files found in {TRENDS_DIR}"
        )

    print(f"Found {len(trend_files)} weekly files.")

    metro_datasets = []

    for file_path in trend_files:
        print(f"Reading {file_path.name}")

        data = pd.read_csv(file_path)

        required_columns = {
            "date",
            "immigration",
            "illegal immigration",
            "border security",
            "deportation",
            "research_metro",
            "google_dma",
        }

        missing_columns = required_columns - set(data.columns)

        if missing_columns:
            raise ValueError(
                f"{file_path.name} is missing columns: "
                f"{sorted(missing_columns)}"
            )

        metro_datasets.append(data)

    panel = pd.concat(
        metro_datasets,
        ignore_index=True,
    )

    panel["date"] = pd.to_datetime(panel["date"])

    panel = panel.sort_values(
        ["research_metro", "date"]
    ).reset_index(drop=True)

    panel["immigration_attention_index"] = panel[
        [
            "immigration",
            "illegal immigration",
            "border security",
            "deportation",
        ]
    ].mean(axis=1)

    characteristics = pd.read_csv(CHARACTERISTICS_PATH)

    print()
    print("Metro characteristics columns:")
    print(characteristics.columns.tolist())

    panel = panel.merge(
        characteristics,
        left_on="research_metro",
        right_on="metro",
        how="left",
        validate="many_to_one",
    )

    missing_characteristics = panel[
        panel["metro"].isna()
    ]["research_metro"].drop_duplicates()

    if not missing_characteristics.empty:
        print()
        print("Metros missing characteristics:")
        print(missing_characteristics.tolist())
    else:
        print()
        print("All metros matched to characteristics.")

    panel["host"] = panel["matches"].gt(0).astype(int)
    panel["post"] = (
        panel["date"] >= pd.Timestamp("2026-06-11")
    ).astype(int)

    panel["host_post"] = (
        panel["host"] * panel["post"]
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    panel.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print()
    print(f"Panel rows: {len(panel)}")
    print(
        f"Metros: {panel['research_metro'].nunique()}"
    )
    print(
        f"Dates: {panel['date'].nunique()}"
    )
    print(f"Saved panel to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()