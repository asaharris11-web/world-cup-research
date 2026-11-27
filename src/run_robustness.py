"""
Robustness checks for the baseline difference-in-differences model.

1. Placebo treatment dates (June 11, 2024 and June 11, 2025), estimated
   on pre-tournament data only. A design that is working should find
   no effect at dates when nothing happened.
2. Tournament weeks only: drops weeks after the final (July 19, 2026).

Writes output/robustness_results.csv and output/did_estimates.png.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.formula.api as smf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PANEL_PATH = PROJECT_ROOT / "data" / "processed" / "world_cup_panel.csv"
OUTPUT_DIR = PROJECT_ROOT / "output"

OUTCOME = "immigration_attention_index"
TREATMENT_DATE = pd.Timestamp("2026-06-11")
FINAL_DATE = pd.Timestamp("2026-07-19")


def estimate(panel: pd.DataFrame, treatment_date: pd.Timestamp) -> dict:
    """Two-way fixed effects DiD with metro-clustered standard errors."""
    data = panel.copy()
    data["host_post"] = data["host"] * (data["date"] >= treatment_date)

    model = smf.ols(
        f"{OUTCOME} ~ host_post + C(research_metro) + C(date)",
        data=data,
    ).fit(
        cov_type="cluster",
        cov_kwds={"groups": data["research_metro"], "use_correction": True},
    )

    low, high = model.conf_int().loc["host_post"]
    return {
        "coef": model.params["host_post"],
        "se": model.bse["host_post"],
        "p_value": model.pvalues["host_post"],
        "ci_low": low,
        "ci_high": high,
        "n_obs": int(model.nobs),
    }


def main():
    panel = pd.read_csv(PANEL_PATH, parse_dates=["date"])
    pre = panel[panel["date"] < TREATMENT_DATE]

    specs = [
        ("Main (June 11, 2026)", panel, TREATMENT_DATE),
        ("Tournament weeks only", panel[panel["date"] <= FINAL_DATE], TREATMENT_DATE),
        ("Placebo: June 2025", pre, pd.Timestamp("2025-06-11")),
        (
            "Placebo: June 2024",
            pre[pre["date"] < pd.Timestamp("2025-06-11")],
            pd.Timestamp("2024-06-11"),
        ),
    ]

    rows = []
    for name, data, date in specs:
        result = estimate(data, date)
        result["specification"] = name
        rows.append(result)
        print(f"{name:28s} {result['coef']:7.3f} (SE {result['se']:.3f}, p = {result['p_value']:.3f})")

    results = pd.DataFrame(rows)[
        ["specification", "coef", "se", "p_value", "ci_low", "ci_high", "n_obs"]
    ]
    OUTPUT_DIR.mkdir(exist_ok=True)
    results.to_csv(OUTPUT_DIR / "robustness_results.csv", index=False)

    plot_estimates(results)


def plot_estimates(results: pd.DataFrame) -> None:
    """Coefficient plot with 95% confidence intervals."""
    fig, ax = plt.subplots(figsize=(7, 3.2))
    y = range(len(results))[::-1]
    colors = ["#1f5fbf"] + ["#8c8c8c"] * (len(results) - 1)

    for yi, (_, row), color in zip(y, results.iterrows(), colors):
        ax.plot([row["ci_low"], row["ci_high"]], [yi, yi], color=color, lw=2)
        ax.plot(row["coef"], yi, "o", color=color, ms=7)
        ax.text(
            row["ci_high"] + 0.05, yi,
            f"{row['coef']:.2f} (p = {row['p_value']:.2f})",
            va="center", fontsize=9, color="#444444",
        )

    ax.axvline(0, color="#555555", lw=1, ls="--")
    ax.set_yticks(list(y))
    ax.set_yticklabels(results["specification"])
    ax.set_xlabel("Host x Post coefficient (index points, 95% CI)")
    ax.set_xlim(-1.3, 1.9)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "did_estimates.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
