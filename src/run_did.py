from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.formula.api as smf


PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Use the cleaned panel if validate_panel.py created it.
CLEAN_PANEL_PATH = (
    PROJECT_ROOT / "data" / "processed" / "world_cup_panel_clean.csv"
)
ORIGINAL_PANEL_PATH = (
    PROJECT_ROOT / "data" / "processed" / "world_cup_panel.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "output"

TREATMENT_DATE = pd.Timestamp("2026-06-11")
OUTCOME = "immigration_attention_index"


def load_panel() -> pd.DataFrame:
    """Load and prepare the panel dataset."""

    if CLEAN_PANEL_PATH.exists():
        input_path = CLEAN_PANEL_PATH
    elif ORIGINAL_PANEL_PATH.exists():
        input_path = ORIGINAL_PANEL_PATH
    else:
        raise FileNotFoundError(
            "Could not find world_cup_panel_clean.csv or "
            "world_cup_panel.csv in data/processed/."
        )

    print(f"Loading panel from: {input_path}")

    panel = pd.read_csv(input_path)

    required_columns = {
        "date",
        "research_metro",
        "host",
        OUTCOME,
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

    numeric_columns = [
        OUTCOME,
        "host",
    ]

    for column in numeric_columns:
        panel[column] = pd.to_numeric(
            panel[column],
            errors="raise",
        )

    # Rebuild treatment variables so they are always consistent.
    panel["post"] = (
        panel["date"] >= TREATMENT_DATE
    ).astype(int)

    panel["host_post"] = (
        panel["host"] * panel["post"]
    )

    panel = panel.sort_values(
        ["research_metro", "date"]
    ).reset_index(drop=True)

    return panel


def print_panel_summary(panel: pd.DataFrame) -> None:
    """Print the information needed before estimation."""

    metro_treatment = (
        panel.groupby("research_metro")["host"]
        .first()
    )

    host_metros = int((metro_treatment == 1).sum())
    control_metros = int((metro_treatment == 0).sum())

    print()
    print("Panel summary")
    print("-" * 50)
    print(f"Rows:             {len(panel):,}")
    print(f"Metros:           {panel['research_metro'].nunique()}")
    print(f"Host metros:      {host_metros}")
    print(f"Control metros:   {control_metros}")
    print(f"First date:       {panel['date'].min().date()}")
    print(f"Last date:        {panel['date'].max().date()}")
    print(f"Treatment date:   {TREATMENT_DATE.date()}")
    print(f"Pre-period rows:  {(panel['post'] == 0).sum():,}")
    print(f"Post-period rows: {(panel['post'] == 1).sum():,}")
    print()


def check_panel_for_did(panel: pd.DataFrame) -> None:
    """Stop if the panel cannot identify a DiD effect."""

    if panel[OUTCOME].isna().any():
        missing_count = int(panel[OUTCOME].isna().sum())
        raise ValueError(
            f"{OUTCOME} contains {missing_count} missing values."
        )

    if panel["host"].nunique() < 2:
        raise ValueError(
            "The panel must contain both host and control metros."
        )

    if panel["post"].nunique() < 2:
        last_date = panel["date"].max().date()

        raise ValueError(
            "\nDifference-in-Differences cannot be estimated yet.\n"
            f"The panel ends on {last_date}, but treatment begins "
            f"on {TREATMENT_DATE.date()}.\n"
            "There are no post-treatment observations.\n\n"
            "Next required action: download and append Google Trends "
            "data covering dates after June 11, 2026, then rebuild "
            "and validate the panel."
        )

    treatment_cells = (
        panel.groupby(["host", "post"])
        .size()
        .unstack(fill_value=0)
    )

    print("Observations by treatment group and period:")
    print(treatment_cells)
    print()

    required_cells = {
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
    }

    observed_cells = set(
        panel.groupby(["host", "post"])
        .size()
        .index
        .tolist()
    )

    if not required_cells.issubset(observed_cells):
        raise ValueError(
            "At least one host/control × pre/post cell is empty."
        )


def plot_group_trends(panel: pd.DataFrame) -> None:
    """Plot average weekly outcomes for host and control metros."""

    weekly_means = (
        panel.groupby(["date", "host"], as_index=False)
        [OUTCOME]
        .mean()
    )

    figure, axis = plt.subplots(figsize=(11, 6))

    for host_value, label in [
        (0, "Control metros"),
        (1, "Host metros"),
    ]:
        group = weekly_means[
            weekly_means["host"] == host_value
        ]

        axis.plot(
            group["date"],
            group[OUTCOME],
            label=label,
        )

    axis.axvline(
        TREATMENT_DATE,
        linestyle="--",
        label="Treatment date",
    )

    axis.set_title(
        "Immigration-related Google search attention"
    )
    axis.set_xlabel("Week")
    axis.set_ylabel("Average immigration attention index")
    axis.legend()
    axis.grid(alpha=0.25)

    figure.tight_layout()

    output_path = OUTPUT_DIR / "host_control_trends.png"
    figure.savefig(output_path, dpi=300)
    plt.close(figure)

    print(f"Saved trend figure to: {output_path}")


def estimate_baseline_did(panel: pd.DataFrame):
    """
    Estimate a two-way fixed-effects Difference-in-Differences model.

    Metro fixed effects account for permanent differences across metros.
    Date fixed effects account for shocks affecting all metros in a week.
    Standard errors are clustered by metro.
    """

    model = smf.ols(
        formula=(
            f"{OUTCOME} ~ host_post "
            "+ C(research_metro) "
            "+ C(date)"
        ),
        data=panel,
    )

    results = model.fit(
        cov_type="cluster",
        cov_kwds={
            "groups": panel["research_metro"],
            "use_correction": True,
        },
    )

    return results


def save_results(results) -> None:
    """Save the complete model output and a compact coefficient table."""

    summary_path = OUTPUT_DIR / "baseline_did_summary.txt"

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as output_file:
        output_file.write(results.summary().as_text())

    confidence_interval = results.conf_int().loc["host_post"]

    coefficient_table = pd.DataFrame(
        {
            "term": ["host_post"],
            "coefficient": [results.params["host_post"]],
            "standard_error": [results.bse["host_post"]],
            "p_value": [results.pvalues["host_post"]],
            "ci_95_lower": [confidence_interval.iloc[0]],
            "ci_95_upper": [confidence_interval.iloc[1]],
            "observations": [int(results.nobs)],
        }
    )

    coefficient_path = (
        OUTPUT_DIR / "baseline_did_coefficient.csv"
    )

    coefficient_table.to_csv(
        coefficient_path,
        index=False,
    )

    print()
    print("Baseline DiD estimate")
    print("-" * 50)
    print(coefficient_table.to_string(index=False))
    print()
    print(f"Saved full model summary to: {summary_path}")
    print(f"Saved coefficient table to: {coefficient_path}")


def main() -> None:
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    panel = load_panel()
    print_panel_summary(panel)

    # This check intentionally stops the script when no post-period
    # observations are available.
    check_panel_for_did(panel)

    plot_group_trends(panel)

    results = estimate_baseline_did(panel)
    save_results(results)


if __name__ == "__main__":
    main()