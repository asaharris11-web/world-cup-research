from pytrends.request import TrendReq

# Connect to Google Trends
pytrends = TrendReq(
    hl="en-US",
    tz=300,
)

# Build a simple U.S. search request
pytrends.build_payload(
    kw_list=["immigration"],
    timeframe="2024-01-01 2026-07-01",
    geo="US",
)

# Request results by designated market area (DMA)
metro_results = pytrends.interest_by_region(
    resolution="DMA",
    inc_low_vol=True,
    inc_geo_code=True,
)

print(metro_results.head(20))
print()
print(metro_results.columns)
print()
print(f"Number of metro areas returned: {len(metro_results)}")