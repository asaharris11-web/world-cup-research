from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PANEL_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "world_cup_panel.csv"
)

TREATMENT_DATE = pd.Timestamp("2026-06-11")


def main() -> None:
    if not PANEL_PATH.exists():
        raise FileNotFoundError(
            f"Panel file not found:\n{PANEL_PATH}"
        )

    panel = pd.read_csv(PANEL_PATH)

    required_columns = {
        "date",
        "research_metro",
        "host",
        "post",
        "host_post",
        "immigration_attention_index",
    }

    missing_columns = required_columns - set(panel.columns)

    if missing_columns:
        raise ValueError(
            "Panel is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    panel["date"] = pd.to_datetime(
        panel["date"],
        errors="raise",
    )

    print("Panel validation")
    print("----------------")
    print(f"Rows:           {len(panel):,}")
    print(
        f"Metros:         "
        f"{panel['research_metro'].nunique()}"
    )
    print(f"Dates:          {panel['date'].nunique()}")
    print(f"First date:     {panel['date'].min().date()}")
    print(f"Last date:      {panel['date'].max().date()}")
    print(f"Treatment date: {TREATMENT_DATE.date()}")
    print()

    counts_by_metro = (
        panel.groupby("research_metro")
        .size()
        .sort_values()
    )

    expected_dates = panel["date"].nunique()

    balanced = counts_by_metro.eq(expected_dates).all()

    print(f"Balanced panel: {balanced}")
    print(
        f"Rows per metro: "
        f"{counts_by_metro.min()} to "
        f"{counts_by_metro.max()}"
    )
    print()

    duplicate_count = panel.duplicated(
        subset=["research_metro", "date"]
    ).sum()

    print(f"Duplicate metro-date rows: {duplicate_count}")

    missing_outcome = panel[
        "immigration_attention_index"
    ].isna().sum()

    print(f"Missing outcome values:    {missing_outcome}")
    print()

    host_by_metro = (
        panel.groupby("research_metro")["host"]
        .first()
    )

    host_count = int((host_by_metro == 1).sum())
    control_count = int((host_by_metro == 0).sum())

    print(f"Host metros:    {host_count}")
    print(f"Control metros: {control_count}")
    print()

    print("Observations by host and post status:")
    print(
        panel.groupby(["host", "post"])
        .size()
        .unstack(fill_value=0)
    )
    print()

    pre_rows = int((panel["post"] == 0).sum())
    post_rows = int((panel["post"] == 1).sum())

    print(f"Pre-treatment rows:  {pre_rows:,}")
    print(f"Post-treatment rows: {post_rows:,}")
    print()

    if duplicate_count > 0:
        raise ValueError(
            "Panel contains duplicate metro-date observations."
        )

    if missing_outcome > 0:
        raise ValueError(
            "Outcome variable contains missing values."
        )

    if not balanced:
        raise ValueError(
            "Panel is not balanced across metros."
        )

    if panel["post"].nunique() < 2:
        raise ValueError(
            "Panel does not contain both pre- and "
            "post-treatment observations."
        )

    if panel["host"].nunique() < 2:
        raise ValueError(
            "Panel does not contain both host and control metros."
        )

    expected_host_post = panel["host"] * panel["post"]

    inconsistent_interactions = (
        panel["host_post"] != expected_host_post
    ).sum()

    if inconsistent_interactions > 0:
        raise ValueError(
            f"{inconsistent_interactions} host_post values "
            "are inconsistent."
        )

    print("Validation passed.")


if __name__ == "__main__":
    main()