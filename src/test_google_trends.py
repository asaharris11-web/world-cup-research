from pytrends.request import TrendReq

# Connect to Google Trends
pytrends = TrendReq(
    hl="en-US",
    tz=300,
)

# Request one search term for the United States
pytrends.build_payload(
    kw_list=["immigration"],
    timeframe="2024-01-01 2026-07-01",
    geo="US",
)

trends = pytrends.interest_over_time()

print(trends.head())
print()
print(trends.tail())