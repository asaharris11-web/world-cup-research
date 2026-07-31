from pytrends.request import TrendReq

pytrends = TrendReq(
    hl="en-US",
    tz=300,
    timeout=(10, 30)
)

search_terms = [
    "immigration",
    "illegal immigration",
    "border security",
    "deportation"
]

pytrends.build_payload(
    kw_list=search_terms,
    timeframe="2024-01-01 2025-12-31",
    geo="501"
)

data = pytrends.interest_over_time()

print(data.head())
print()
print(data.tail())

data.to_csv("data/raw/new_york_immigration_terms_weekly.csv")