from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_TRENDS_DIR = PROJECT_ROOT / "data" / "raw" / "google_trends"
AUDIT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "google_trends_audit.csv"

EXPECTED_TERMS = {
    "immigration",
    "illegal immigration",
    "border security",
    "deportation",
}


def audit_file(file_path: Path) -> dict:
    """Inspect one Google Trends CSV and return its audit results."""

    result = {
        "file_name": file_path.name,
        "file_path": str(file_path.relative_to(PROJECT_ROOT)),
        "rows": None,
        "first_date": None,
        "last_date": None,
        "duplicate_dates": None,
        "missing_weeks": None,
        "missing_values": None,
        "has_expected_terms": False,
        "has_is_partial": False,
        "passed": False,
        "error": "",
    }

    try:
        df = pd.read_csv(file_path)

        # Find the date column.
        date_candidates = [
            column
            for column in df.columns
            if column.strip().lower() in {"date", "week"}
        ]

        if not date_candidates:
            raise ValueError(f"No date or week column found. Columns: {list(df.columns)}")

        date_column = date_candidates[0]
        df[date_column] = pd.to_datetime(df[date_column], errors="coerce")

        invalid_dates = int(df[date_column].isna().sum())
        if invalid_dates > 0:
            raise ValueError(f"{invalid_dates} rows contain invalid dates")

        df = df.sort_values(date_column).reset_index(drop=True)

        normalized_columns = {
            column.strip().lower(): column for column in df.columns
        }

        present_terms = EXPECTED_TERMS.intersection(normalized_columns)
        has_expected_terms = present_terms == EXPECTED_TERMS

        duplicate_dates = int(df[date_column].duplicated().sum())

        expected_dates = pd.date_range(
            start=df[date_column].min(),
            end=df[date_column].max(),
            freq="7D",
        )

        actual_dates = set(df[date_column])
        missing_weeks = sum(date not in actual_dates for date in expected_dates)

        term_columns = [
            normalized_columns[term]
            for term in EXPECTED_TERMS
            if term in normalized_columns
        ]

        missing_values = (
            int(df[term_columns].isna().sum().sum())
            if term_columns
            else None
        )

        has_is_partial = any(
            column.strip().lower() == "ispartial"
            for column in df.columns
        )

        passed = (
            has_expected_terms
            and duplicate_dates == 0
            and missing_weeks == 0
            and missing_values == 0
        )

        result.update(
            {
                "rows": len(df),
                "first_date": df[date_column].min().date(),
                "last_date": df[date_column].max().date(),
                "duplicate_dates": duplicate_dates,
                "missing_weeks": missing_weeks,
                "missing_values": missing_values,
                "has_expected_terms": has_expected_terms,
                "has_is_partial": has_is_partial,
                "passed": passed,
            }
        )

    except Exception as exc:
        result["error"] = str(exc)

    return result


def main() -> None:
    csv_files = sorted(RAW_TRENDS_DIR.rglob("*.csv"))

    # Exclude download logs and other administrative CSVs.
    csv_files = [
        file_path
        for file_path in csv_files
        if "log" not in file_path.stem.lower()
    ]

    if not csv_files:
        raise FileNotFoundError(
            f"No Google Trends CSV files found in {RAW_TRENDS_DIR}"
        )

    print(f"Auditing {len(csv_files)} Google Trends files...")

    audit_results = [audit_file(file_path) for file_path in csv_files]
    audit_df = pd.DataFrame(audit_results)

    AUDIT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    audit_df.to_csv(AUDIT_OUTPUT, index=False)

    passed = int(audit_df["passed"].sum())
    failed = len(audit_df) - passed

    print("\nAudit complete")
    print(f"Files checked: {len(audit_df)}")
    print(f"Passed:        {passed}")
    print(f"Failed:        {failed}")
    print(f"Audit saved:   {AUDIT_OUTPUT}")

    print("\nDate ranges:")
    print(
        audit_df.groupby(["first_date", "last_date"], dropna=False)
        .size()
        .reset_index(name="file_count")
        .to_string(index=False)
    )

    if failed > 0:
        print("\nFiles requiring attention:")
        columns = [
            "file_name",
            "rows",
            "missing_weeks",
            "duplicate_dates",
            "missing_values",
            "error",
        ]
        print(
            audit_df.loc[~audit_df["passed"], columns]
            .to_string(index=False)
        )


if __name__ == "__main__":
    main()