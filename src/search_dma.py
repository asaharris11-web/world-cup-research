from pytrends.request import TrendReq

pytrends = TrendReq(
    hl="en-US",
    tz=300,
    timeout=(10, 30)
)

pytrends.build_payload(
    kw_list=["immigration"],
    timeframe="2024-01-01 2026-07-01",
    geo="US"
)

metros = pytrends.interest_by_region(
    resolution="DMA",
    inc_geo_code=True,
    inc_low_vol=True
)

search_terms = [
    "Atlanta",
    "Boston",
    "Dallas",
    "Houston",
    "Kansas",
    "Los Angeles",
    "Miami",
    "New York",
    "Philadelphia",
    "San Francisco",
    "Seattle",
    "Charlotte",
    "Denver",
    "Minneapolis",
    "Nashville",
    "Phoenix",
    "Portland",
    "San Diego",
    "Tampa",
    "Austin",
    "Columbus",
]

print(metros.head())
print()
print(metros.columns)

metros.to_csv(
    "data/raw/google_dma_codes.csv",
    index=True
)
print(metros[metros.index.str.contains("Tampa", case=False)])