from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


# ------------------------------------------------------------
# File paths
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHARACTERISTICS_FILE = (
    PROJECT_ROOT / "data" / "processed" / "all_dma_characteristics.csv"
)

PRETRENDS_FILE = (
    PROJECT_ROOT / "data" / "processed" / "dma_pretrend_statistics.csv"
)

SELECTED_CONTROLS_FILE = (
    PROJECT_ROOT / "data" / "processed" / "selected_control_dmas.csv"
)

MATCHING_PAIRS_FILE = (
    PROJECT_ROOT / "output" / "matching_pairs.csv"
)

BALANCE_FILE = (
    PROJECT_ROOT / "output" / "matching_balance.csv"
)


# ------------------------------------------------------------
# Matching settings
# ------------------------------------------------------------

NUMBER_OF_CONTROLS = 3
MINIMUM_HOST_DISTANCE_MILES = 100

MATCH_VARIABLES = [
    "log_population",
    "foreign_born_pct",
    "trump_vote_pct",
    "unemployment_pct",
    "log_median_income",
    "pre_mean_attention",
    "pre_sd_attention",
    "pre_trend_attention",
]


def load_matching_data() -> pd.DataFrame:
    """
    Load DMA characteristics and pre-treatment outcome statistics.

    Returns
    -------
    pd.DataFrame
        One row per DMA with all variables needed for matching.
    """

    characteristics = pd.read_csv(
        CHARACTERISTICS_FILE,
        dtype={"dma_code": str},
    )

    pretrends = pd.read_csv(
        PRETRENDS_FILE,
        dtype={"dma_code": str},
    )

    data = characteristics.merge(
        pretrends,
        on="dma_code",
        how="left",
        validate="one_to_one",
    )

    data["log_population"] = np.log(data["population"])
    data["log_median_income"] = np.log(data["median_income"])

    return data


def validate_data(data: pd.DataFrame) -> None:
    """
    Check that the matching dataset has the required columns and valid values.
    """

    required_columns = {
        "dma_code",
        "google_dma",
        "host",
        "region",
        "distance_to_nearest_host_miles",
        *MATCH_VARIABLES,
    }

    missing_columns = required_columns.difference(data.columns)

    if missing_columns:
        raise ValueError(
            "The matching dataset is missing these columns: "
            f"{sorted(missing_columns)}"
        )

    duplicate_codes = data["dma_code"].duplicated()

    if duplicate_codes.any():
        duplicated = data.loc[duplicate_codes, "dma_code"].tolist()
        raise ValueError(
            f"DMA codes must be unique. Duplicates found: {duplicated}"
        )

    invalid_host_values = ~data["host"].isin([0, 1])

    if invalid_host_values.any():
        raise ValueError("The host variable must contain only 0 and 1.")


def create_eligible_pool(data: pd.DataFrame) -> pd.DataFrame:
    """
    Remove control DMAs that are too close to a host DMA or have missing data.

    Host DMAs are retained even though their distance to a host is zero.
    """

    hosts = data.loc[data["host"] == 1].copy()

    controls = data.loc[
        (data["host"] == 0)
        & (
            data["distance_to_nearest_host_miles"]
            >= MINIMUM_HOST_DISTANCE_MILES
        )
    ].copy()

    hosts = hosts.dropna(subset=MATCH_VARIABLES)
    controls = controls.dropna(subset=MATCH_VARIABLES)

    if hosts.empty:
        raise ValueError("No host DMAs remain after removing missing values.")

    if controls.empty:
        raise ValueError("No eligible control DMAs remain.")

    eligible_data = pd.concat(
        [hosts, controls],
        ignore_index=True,
    )

    return eligible_data


def standardize_within_region(
    regional_data: pd.DataFrame,
) -> pd.DataFrame:
    """
    Standardize matching variables within a Census region.

    Standardization places variables measured in different units on a
    comparable scale. Each standardized variable will have approximately
    mean zero and standard deviation one within the region.
    """

    regional_data = regional_data.copy()

    scaler = StandardScaler()

    standardized_values = scaler.fit_transform(
        regional_data[MATCH_VARIABLES]
    )

    standardized_columns = [
        f"z_{column}" for column in MATCH_VARIABLES
    ]

    regional_data[standardized_columns] = standardized_values

    return regional_data


def match_host_to_controls(
    host_row: pd.Series,
    controls: pd.DataFrame,
    standardized_columns: list[str],
) -> pd.DataFrame:
    """
    Calculate distances between one host DMA and all eligible controls.
    """

    controls = controls.copy()

    host_values = host_row[standardized_columns].to_numpy(dtype=float)
    control_values = controls[standardized_columns].to_numpy(dtype=float)

    differences = control_values - host_values

    controls["match_distance"] = np.sqrt(
        np.sum(differences ** 2, axis=1)
    )

    matches = controls.nsmallest(
        NUMBER_OF_CONTROLS,
        "match_distance",
    ).copy()

    matches["host_dma_code"] = host_row["dma_code"]
    matches["host_google_dma"] = host_row["google_dma"]
    matches["match_rank"] = range(1, len(matches) + 1)

    return matches


def perform_matching(data: pd.DataFrame) -> pd.DataFrame:
    """
    Match every host DMA to its closest controls within the same region.
    """

    all_matches = []

    for region, regional_data in data.groupby("region"):
        regional_data = standardize_within_region(regional_data)

        hosts = regional_data.loc[
            regional_data["host"] == 1
        ].copy()

        controls = regional_data.loc[
            regional_data["host"] == 0
        ].copy()

        if hosts.empty:
            continue

        if controls.empty:
            raise ValueError(
                f"Region '{region}' contains hosts but no eligible controls."
            )

        standardized_columns = [
            f"z_{column}" for column in MATCH_VARIABLES
        ]

        for _, host_row in hosts.iterrows():
            matches = match_host_to_controls(
                host_row=host_row,
                controls=controls,
                standardized_columns=standardized_columns,
            )

            matches["region"] = region
            all_matches.append(matches)

    if not all_matches:
        raise ValueError("No matching pairs were created.")

    matching_pairs = pd.concat(
        all_matches,
        ignore_index=True,
    )

    matching_pairs = matching_pairs.rename(
        columns={
            "dma_code": "control_dma_code",
            "google_dma": "control_google_dma",
        }
    )

    columns_to_keep = [
        "host_dma_code",
        "host_google_dma",
        "control_dma_code",
        "control_google_dma",
        "region",
        "match_rank",
        "match_distance",
    ]

    return matching_pairs[columns_to_keep]


def create_control_weights(
    matching_pairs: pd.DataFrame,
) -> pd.DataFrame:
    """
    Count how often each control is selected.

    A control selected for several hosts contributes more heavily to the
    matched comparison group. The resulting variable can later be used to
    construct regression or summary weights.
    """

    control_usage = (
        matching_pairs
        .groupby(
            ["control_dma_code", "control_google_dma"],
            as_index=False,
        )
        .agg(
            number_of_matches=(
                "host_dma_code",
                "count",
            ),
            average_match_distance=(
                "match_distance",
                "mean",
            ),
        )
    )

    control_usage["control_weight"] = (
        control_usage["number_of_matches"]
        / NUMBER_OF_CONTROLS
    )

    return control_usage


def calculate_balance(
    data: pd.DataFrame,
    control_usage: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate standardized mean differences before and after matching.

    Values closer to zero indicate better covariate balance.
    """

    hosts = data.loc[data["host"] == 1].copy()
    all_controls = data.loc[data["host"] == 0].copy()

    matched_controls = all_controls.merge(
        control_usage[
            ["control_dma_code", "control_weight"]
        ],
        left_on="dma_code",
        right_on="control_dma_code",
        how="inner",
        validate="one_to_one",
    )

    balance_rows = []

    for variable in MATCH_VARIABLES:
        host_mean = hosts[variable].mean()
        all_control_mean = all_controls[variable].mean()

        matched_control_mean = np.average(
            matched_controls[variable],
            weights=matched_controls["control_weight"],
        )

        pooled_sd = np.sqrt(
            (
                hosts[variable].var(ddof=1)
                + all_controls[variable].var(ddof=1)
            )
            / 2
        )

        if pooled_sd == 0 or np.isnan(pooled_sd):
            before_smd = np.nan
            after_smd = np.nan
        else:
            before_smd = (
                host_mean - all_control_mean
            ) / pooled_sd

            after_smd = (
                host_mean - matched_control_mean
            ) / pooled_sd

        balance_rows.append(
            {
                "variable": variable,
                "host_mean": host_mean,
                "all_control_mean": all_control_mean,
                "matched_control_mean": matched_control_mean,
                "smd_before_matching": before_smd,
                "smd_after_matching": after_smd,
            }
        )

    return pd.DataFrame(balance_rows)


def main() -> None:
    """
    Run the complete control-selection process.
    """

    data = load_matching_data()
    validate_data(data)

    eligible_data = create_eligible_pool(data)

    matching_pairs = perform_matching(eligible_data)

    selected_controls = create_control_weights(matching_pairs)

    balance = calculate_balance(
        data=eligible_data,
        control_usage=selected_controls,
    )

    SELECTED_CONTROLS_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    MATCHING_PAIRS_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    selected_controls.to_csv(
        SELECTED_CONTROLS_FILE,
        index=False,
    )

    matching_pairs.to_csv(
        MATCHING_PAIRS_FILE,
        index=False,
    )

    balance.to_csv(
        BALANCE_FILE,
        index=False,
    )

    print("Control selection completed.")
    print(f"Matching pairs: {len(matching_pairs):,}")
    print(
        "Unique control DMAs: "
        f"{selected_controls['control_dma_code'].nunique():,}"
    )
    print(f"Saved controls to: {SELECTED_CONTROLS_FILE}")
    print(f"Saved matching pairs to: {MATCHING_PAIRS_FILE}")
    print(f"Saved balance table to: {BALANCE_FILE}")


if __name__ == "__main__":
    main()