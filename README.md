# World Cup Hosting and Immigration Search Attention

Did hosting 2026 FIFA World Cup matches change how much people in host cities searched for immigration topics? This project uses weekly Google Trends data and a difference-in-differences design to find out.

**Result:** no statistically significant effect. Hosting raised a four-term immigration attention index by an estimated **0.38 points** (SE 0.39, p = 0.33, 95% CI -0.39 to 1.15), about 4% of the pre-tournament mean. Placebo tests at June 2024 and June 2025 also show no effect.

![Host vs control search attention](output/host_control_trends.png)

## Data

- **Outcome:** weekly Google Trends interest (via `pytrends`) for "immigration," "illegal immigration," "border security," and "deportation," averaged into an index (0 to 100 scale).
- **Panel:** 21 Nielsen DMAs x 135 weeks (Dec 31, 2023 to Jul 26, 2026) = 2,835 observations.
- **Treated (11 hosts):** Atlanta, Boston, Dallas, Houston, Kansas City, Los Angeles, Miami, New York/New Jersey, Philadelphia, San Francisco Bay Area, Seattle.
- **Controls (10):** Austin, Charlotte, Columbus, Denver, Minneapolis, Nashville, Phoenix, Portland, San Diego, Tampa. Chosen by nearest-neighbor matching on population, foreign-born share, vote share, unemployment, median income, and pre-period search trends, at least 100 miles from any host.

## Method

Two-way fixed effects difference-in-differences:

```
Y_mt = b * (Host_m x Post_t) + metro FE + week FE + e_mt
```

Treatment begins June 11, 2026 (opening match). Standard errors are clustered by metro.

## Results

| Specification | Estimate | SE | p |
| --- | --- | --- | --- |
| Main (June 11, 2026) | 0.380 | 0.392 | 0.33 |
| Tournament weeks only | 0.304 | 0.420 | 0.47 |
| Placebo: June 2025 | -0.278 | 0.374 | 0.46 |
| Placebo: June 2024 | -0.211 | 0.266 | 0.43 |

## Repository structure

```
src/
  download_all_dma_trends.py   # pull Google Trends for each DMA
  select_control_dmas.py       # match non-host DMAs to hosts
  build_panel_dataset.py       # merge trends + metro characteristics, build index
  run_did.py                   # estimate the DiD model, save outputs
  run_robustness.py            # placebo dates and tournament-only check
data/processed/                # cleaned panel and metro characteristics
output/                        # coefficient tables, regression summary, charts
paper/                         # LaTeX research brief (main.tex) and compiled PDF
```

## Reproduce

```bash
pip install pandas numpy statsmodels scikit-learn matplotlib pytrends
python src/download_all_dma_trends.py
python src/select_control_dmas.py
python src/build_panel_dataset.py
python src/run_did.py
python src/run_robustness.py
```

Note: Google Trends returns sampled data, so a fresh download will differ slightly from the saved panel. Use `data/processed/world_cup_panel.csv` to reproduce the exact numbers above.

Full write-up: [paper/main.pdf](paper/main.pdf)

## Limitations

Seven post-treatment weeks and 21 clusters limit statistical power; the design rules out large effects but not small ones. Two of the four search terms are zero in most metro-weeks. Planned extensions: event-study leads and lags, match-count dose response, wild cluster bootstrap, and a longer post-period.

## Author

Asa Harris, Economics, NC State University
