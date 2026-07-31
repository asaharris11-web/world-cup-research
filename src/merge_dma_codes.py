from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CROSSWALK_PATH = PROJECT_ROOT / "data" / "raw" / "metro_dma_crosswalk.csv"
DMA_CODES_PATH = PROJECT_ROOT / "data" / "raw" / "google_dma_codes.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "metro_dma_crosswalk_with_codes.csv"


def main():
    crosswalk = pd.read_csv(CROSSWALK_PATH)
    dma_codes = pd.read_csv(DMA_CODES_PATH)

    dma_codes = dma_codes[
        ["geoName", "geoCode"]
    ].rename(
        columns={
            "geoName": "Google_DMA",
            "geoCode": "Google_DMA_Code",
        }
    )

    merged = crosswalk.merge(
        dma_codes,
        on="Google_DMA",
        how="left",
        validate="many_to_one",
    )

    print(merged)
    print()

    missing = merged[merged["Google_DMA_Code"].isna()]

    if not missing.empty:
        print("Metros with missing DMA codes:")
        print(missing[["Research_Metro", "Google_DMA"]])
    else:
        print("All metros matched successfully.")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(OUTPUT_PATH, index=False)

    print()
    print(f"Saved merged crosswalk to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()