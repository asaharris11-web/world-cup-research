from pathlib import Path
import random
import time

import pandas as pd
from pytrends.request import TrendReq


# --------------------------------------------------
# Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CROSSWALK_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "metro_dma_crosswalk_with_codes.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "google_trends_2026_update"
    / "host"
)

LOG_PATH = OUTPUT_DIR / "host_download_log.csv"


# --------------------------------------------------
# Google Trends settings
# --------------------------------------------------

SEARCH_TERMS = [
    "immigration",
    "illegal immigration",
    "border security",
    "deportation",
]

# Use the most recent completed Sunday.
TIMEFRAME = "2024-01-01 2026-07-26"

MAX_RETRIES = 5

# Delay after successful downloads.
MIN_DELAY_SECONDS = 180
MAX_DELAY_SECONDS = 300

# First retry waits approximately this long.
INITIAL_BACKOFF_SECONDS = 180


def safe_filename(text: str) -> str:
    """Convert a metro name into a safe CSV filename."""

    return (
        str(text)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("/", "_")
        .replace("\\", "_")
        .replace(",", "")
        .replace(".", "")
        .replace("–", "-")
        .replace("—", "-")
    )


def create_pytrends_client() -> TrendReq:
    """Create a fresh Google Trends connection."""

    return TrendReq(
        hl="en-US",
        tz=300,
        timeout=(10, 30),
    )


def download_dma(
    research_metro: str,
    google_dma: str,
) -> pd.DataFrame:
    """
    Download one DMA, retrying temporary failures with
    exponential backoff.
    """

    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            print(
                f"  Attempt {attempt}/{MAX_RETRIES}: "
                f"{research_metro}"
            )

            # A fresh client can help after a failed or rate-limited request.
            pytrends = create_pytrends_client()

            pytrends.build_payload(
                kw_list=SEARCH_TERMS,
                timeframe=TIMEFRAME,
                geo=google_dma,
            )

            data = pytrends.interest_over_time()

            if data.empty:
                raise ValueError(
                    "Google Trends returned no observations."
                )

            data = data.reset_index()

            required_columns = {"date", *SEARCH_TERMS}
            missing_columns = required_columns.difference(data.columns)

            if missing_columns:
                raise ValueError(
                    "Downloaded data are missing required columns: "
                    f"{sorted(missing_columns)}"
                )

            data["date"] = pd.to_datetime(
                data["date"],
                errors="raise",
            )

            data["research_metro"] = research_metro
            data["google_dma"] = google_dma

            data = data.sort_values("date").reset_index(drop=True)

            return data

        except Exception as error:
            last_error = error
            print(f"  Attempt failed: {error}")

            if attempt < MAX_RETRIES:
                backoff = (
                    INITIAL_BACKOFF_SECONDS
                    * (2 ** (attempt - 1))
                    + random.uniform(0, 10)
                )

                print(
                    f"  Waiting {backoff:.1f} seconds "
                    "before retrying..."
                )

                time.sleep(backoff)

    raise RuntimeError(
        f"All {MAX_RETRIES} attempts failed. "
        f"Last error: {last_error}"
    )


def load_existing_log() -> list[dict]:
    """Load the existing log so the script can be resumed safely."""

    if not LOG_PATH.exists():
        return []

    try:
        old_log = pd.read_csv(LOG_PATH)
        return old_log.to_dict("records")
    except Exception as error:
        print(f"Warning: existing log could not be read: {error}")
        return []


def save_log(download_log: list[dict]) -> None:
    """Save the log after every DMA."""

    pd.DataFrame(download_log).to_csv(
        LOG_PATH,
        index=False,
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not CROSSWALK_PATH.exists():
        raise FileNotFoundError(
            f"Crosswalk not found:\n{CROSSWALK_PATH}"
        )

    crosswalk = pd.read_csv(CROSSWALK_PATH)

    required_crosswalk_columns = {
        "Research_Metro",
        "Google_DMA_Code",
    }

    missing_crosswalk_columns = (
        required_crosswalk_columns.difference(crosswalk.columns)
    )

    if missing_crosswalk_columns:
        raise ValueError(
            "Crosswalk is missing required columns: "
            f"{sorted(missing_crosswalk_columns)}\n"
            f"Available columns: {crosswalk.columns.tolist()}"
        )

    crosswalk = crosswalk.dropna(
        subset=["Research_Metro", "Google_DMA_Code"]
    ).copy()

    crosswalk["Research_Metro"] = (
        crosswalk["Research_Metro"]
        .astype(str)
        .str.strip()
    )

    crosswalk["Google_DMA_Code"] = (
        pd.to_numeric(
            crosswalk["Google_DMA_Code"],
            errors="raise",
        )
        .astype(int)
        .astype(str)
    )

    crosswalk = crosswalk.drop_duplicates(
        subset=["Google_DMA_Code"]
    ).reset_index(drop=True)

    print("Host Google Trends refresh")
    print("--------------------------")
    print(f"DMAs in crosswalk: {len(crosswalk)}")
    print(f"Timeframe:         {TIMEFRAME}")
    print(f"Output folder:     {OUTPUT_DIR}")
    print()

    download_log = load_existing_log()

    successes = 0
    failures = 0
    skipped = 0

    for position, row in crosswalk.iterrows():
        research_metro = row["Research_Metro"]
        google_dma = row["Google_DMA_Code"]

        filename = f"{safe_filename(research_metro)}_weekly.csv"
        output_path = OUTPUT_DIR / filename

        print(
            f"[{position + 1}/{len(crosswalk)}] "
            f"{research_metro} — DMA {google_dma}"
        )

        # Resume-safe behavior: preserve valid completed files.
        if output_path.exists():
            try:
                existing = pd.read_csv(
                    output_path,
                    parse_dates=["date"],
                )

                expected_columns = {
                    "date",
                    *SEARCH_TERMS,
                    "research_metro",
                    "google_dma",
                }

                valid_existing_file = (
                    not existing.empty
                    and expected_columns.issubset(existing.columns)
                    and existing["date"].max()
                    >= pd.Timestamp("2026-07-19")
                )

                if valid_existing_file:
                    print(
                        f"  Skipping existing valid file "
                        f"({len(existing)} rows)."
                    )
                    skipped += 1
                    print()
                    continue

                print(
                    "  Existing file is incomplete or invalid; "
                    "downloading again."
                )

            except Exception:
                print(
                    "  Existing file could not be validated; "
                    "downloading again."
                )

        try:
            data = download_dma(
                research_metro=research_metro,
                google_dma=google_dma,
            )

            data.to_csv(output_path, index=False)

            first_date = data["date"].min().date()
            last_date = data["date"].max().date()

            result = {
                "research_metro": research_metro,
                "google_dma": google_dma,
                "status": "success",
                "rows": len(data),
                "first_date": first_date,
                "last_date": last_date,
                "timeframe": TIMEFRAME,
                "output_file": filename,
                "error": "",
            }

            download_log.append(result)
            save_log(download_log)

            successes += 1

            print(f"  Saved: {output_path.name}")
            print(f"  Rows:  {len(data)}")
            print(f"  Dates: {first_date} through {last_date}")

        except Exception as error:
            result = {
                "research_metro": research_metro,
                "google_dma": google_dma,
                "status": "failed",
                "rows": 0,
                "first_date": "",
                "last_date": "",
                "timeframe": TIMEFRAME,
                "output_file": filename,
                "error": str(error),
            }

            download_log.append(result)
            save_log(download_log)

            failures += 1
            print(f"  Download failed: {error}")

        print()

        delay = random.uniform(
            MIN_DELAY_SECONDS,
            MAX_DELAY_SECONDS,
        )

        print(f"Waiting {delay:.1f} seconds...")
        time.sleep(delay)
        print()

    print("Download finished")
    print("-----------------")
    print(f"Successful downloads: {successes}")
    print(f"Skipped valid files:  {skipped}")
    print(f"Failed downloads:     {failures}")
    print(f"Log saved to:         {LOG_PATH}")
    print(f"Data saved to:        {OUTPUT_DIR}")


if __name__ == "__main__":
    main()