from pytrends.request import TrendReq

pytrends = TrendReq(
    hl="en-US",
    tz=300
)

pytrends.build_payload(
    kw_list=["immigration"],
    timeframe="2024-01-01 2025-12-31",
    geo="501"
)

data = pytrends.interest_over_time()
data.to_csv("data/raw/new_york_immigration_weekly.csv")

print(data.head())
print()
print(data.tail())
print()
print(data.index.to_series().diff().value_counts())