from fredapi import Fred as fred
fred = fred(api_key='a9f5f7b4b8b3dc3f09e381bf30cef8ce')
search_res=fred.search('china base rate', limit=20, order_by='popularity', sort_order='desc') # Example usage
search_res.head()
print(search_res)