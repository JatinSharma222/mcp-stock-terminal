def why_prompt(ticker, date):
    return f"""
Perform event attribution.

Ticker: {ticker}
Date: {date}

Steps:
1. Call attribute_event
2. Analyse news relevance
3. Explain cause clearly
"""