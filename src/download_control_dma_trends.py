from pathlib import Path
import time

import pandas as pd
from pytrends.request import TrendReq


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DMA_UNIVERSE_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "all_dma_universe.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "google_trends"
    / "control"
)

LOG_PATH = OUTPUT_DIR / "control_download_log.csv"

SEARCH_TERMS = [
    "immigration",
    "illegal immigration",
    "border security",
    "deportation",
]

TIMEFRAME = "2024-01-01 2025-12-31"


def safe_filename(text):
    """
    Convert a DMA name into a safe filename.
    """

    return (
        str(text)
        .lower()
        .replace(" ", "_")
        .replace("/", "_")
        .replace("\\", "_")
        .replace(",", "")
        .replace(".", "")
        .replace("(", "")
        .replace(")", "")
    )


def load_control_dmas():
    """
    Load the DMA universe and keep only non-host DMAs.
    """

    dma_universe = pd.read_csv(
        DMA_UNIVERSE_FILE,
        dtype={"dma_code": str},
    )

    required_columns = {
        "google_dma",
        "dma_code",
        "host",
    }

    missing_columns = required_columns.difference(
        dma_universe.columns
    )

    if missing_columns:
        raise ValueError(
            "DMA universe is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    control_dmas = dma_universe.loc[
        dma_universe["host"] == 0
    ].copy()

    control_dmas = control_dmas.dropna(
        subset=["google_dma", "dma_code"]
    )

    return control_dmas


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    control_dmas = load_control_dmas()

    print("Control DMA columns:")
    print(control_dmas.columns.tolist())
    print()
    print(f"Control DMAs loaded: {len(control_dmas)}")
    print()

    pytrends = TrendReq(
        hl="en-US",
        tz=300,
        timeout=(10, 30),
    )

    download_log = []

    for _, row in control_dmas.iterrows():
        dma_name = row["google_dma"]
        dma_code = str(row["dma_code"])

        print(f"Downloading {dma_name}...")

        try:
            pytrends.build_payload(
                kw_list=SEARCH_TERMS,
                timeframe=TIMEFRAME,
                geo=dma_code,
            )

            data = pytrends.interest_over_time()

            if data.empty:
                raise ValueError(
                    "Google Trends returned no observations."
                )

            data = data.reset_index()

            if "isPartial" in data.columns:
                data = data.drop(
                    columns=["isPartial"]
                )

            data["research_metro"] = dma_name
            data["google_dma"] = dma_name
            data["dma_code"] = dma_code
            data["host"] = 0

            filename = (
                f"{safe_filename(dma_name)}_weekly.csv"
            )

            output_path = OUTPUT_DIR / filename

            data.to_csv(
                output_path,
                index=False,
            )

            download_log.append(
                {
                    "research_metro": dma_name,
                    "google_dma": dma_name,
                    "dma_code": dma_code,
                    "status": "success",
                    "rows": len(data),
                    "error": "",
                }
            )

            print(
                f"Saved {len(data)} rows "
                f"to {output_path.name}"
            )

        except Exception as error:
            download_log.append(
                {
                    "research_metro": dma_name,
                    "google_dma": dma_name,
                    "dma_code": dma_code,
                    "status": "failed",
                    "rows": 0,
                    "error": str(error),
                }
            )

            print(f"Failed: {error}")

        pd.DataFrame(download_log).to_csv(
            LOG_PATH,
            index=False,
        )

        time.sleep(5)

    print()
    print("Download finished.")
    print(f"Log saved to: {LOG_PATH}")


if __name__ == "__main__":
    main()