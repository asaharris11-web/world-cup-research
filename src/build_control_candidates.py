from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DMA_CODES_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "google_dma_codes.csv"
)

HOST_CROSSWALK_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "metro_dma_crosswalk_with_codes.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "all_dma_universe.csv"
)


def load_dma_codes() -> pd.DataFrame:
    """
    Load the complete Google DMA list and retain only names and codes.
    """

    dma_codes = pd.read_csv(DMA_CODES_FILE)

    required_columns = {
        "geoName",
        "geoCode",
    }

    missing_columns = required_columns.difference(dma_codes.columns)

    if missing_columns:
        raise ValueError(
            "DMA file is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    dma_codes = dma_codes[
        ["geoName", "geoCode"]
    ].copy()

    dma_codes = dma_codes.rename(
        columns={
            "geoName": "google_dma",
            "geoCode": "dma_code",
        }
    )

    # Google DMA codes were read as numbers such as 524.0.
    # Convert them to clean strings such as "524".
    dma_codes["dma_code"] = (
        pd.to_numeric(
            dma_codes["dma_code"],
            errors="coerce",
        )
        .astype("Int64")
        .astype("string")
    )

    dma_codes["google_dma"] = (
        dma_codes["google_dma"]
        .astype("string")
        .str.strip()
    )

    dma_codes = dma_codes.dropna(
        subset=["google_dma", "dma_code"]
    )

    dma_codes = dma_codes.drop_duplicates(
        subset=["dma_code"]
    )

    return dma_codes


def load_host_crosswalk() -> pd.DataFrame:
    """
    Load the 21 host metro-to-DMA matches.
    """

    hosts = pd.read_csv(HOST_CROSSWALK_FILE)

    required_columns = {
        "Research_Metro",
        "Google_DMA",
        "Google_DMA_Code",
    }

    missing_columns = required_columns.difference(hosts.columns)

    if missing_columns:
        raise ValueError(
            "Host crosswalk is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    hosts = hosts.rename(
        columns={
            "Research_Metro": "research_metro",
            "Google_DMA": "host_google_dma",
            "Google_DMA_Code": "dma_code",
        }
    )

    hosts["dma_code"] = (
        pd.to_numeric(
            hosts["dma_code"],
            errors="coerce",
        )
        .astype("Int64")
        .astype("string")
    )

    hosts = hosts[
        [
            "dma_code",
            "research_metro",
            "host_google_dma",
        ]
    ].copy()

    return hosts


def build_dma_universe(
    dma_codes: pd.DataFrame,
    hosts: pd.DataFrame,
) -> pd.DataFrame:
    """
    Add host status to every Google DMA.
    """

    dma_universe = dma_codes.merge(
        hosts,
        on="dma_code",
        how="left",
        validate="one_to_one",
    )

    dma_universe["host"] = (
        dma_universe["research_metro"]
        .notna()
        .astype(int)
    )

    dma_universe = dma_universe.sort_values(
        by=["host", "google_dma"],
        ascending=[False, True],
    ).reset_index(drop=True)

    return dma_universe


def validate_dma_universe(
    dma_universe: pd.DataFrame,
) -> None:
    """
    Confirm that every host matched and DMA codes are unique.
    """

    duplicate_codes = dma_universe["dma_code"].duplicated()

    if duplicate_codes.any():
        duplicated = (
            dma_universe.loc[
                duplicate_codes,
                "dma_code",
            ]
            .tolist()
        )

        raise ValueError(
            f"Duplicate DMA codes found: {duplicated}"
        )

    host_count = int(dma_universe["host"].sum())

    if host_count != 21:
        unmatched_hosts = dma_universe.loc[
            (
                dma_universe["research_metro"].notna()
                & (dma_universe["host"] == 0)
            )
        ]

        raise ValueError(
            "Expected 21 host DMAs, but found "
            f"{host_count}.\n"
            f"Possible unmatched rows:\n{unmatched_hosts}"
        )


def main() -> None:
    dma_codes = load_dma_codes()
    hosts = load_host_crosswalk()

    dma_universe = build_dma_universe(
        dma_codes=dma_codes,
        hosts=hosts,
    )

    validate_dma_universe(dma_universe)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    dma_universe.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print("DMA universe created successfully.")
    print(f"Total DMAs: {len(dma_universe):,}")
    print(
        "Host DMAs: "
        f"{int(dma_universe['host'].sum()):,}"
    )
    print(
        "Non-host DMAs: "
        f"{int((dma_universe['host'] == 0).sum()):,}"
    )
    print(f"Saved to: {OUTPUT_FILE}")

    print("\nHost DMA rows:")
    print(
        dma_universe.loc[
            dma_universe["host"] == 1,
            [
                "research_metro",
                "google_dma",
                "dma_code",
            ],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()