from pytrends.request import TrendReq

pytrends = TrendReq(hl="en-US", tz=300)

codes = pytrends.geo_data()

print(codes.head())
print()
print(codes.columns)