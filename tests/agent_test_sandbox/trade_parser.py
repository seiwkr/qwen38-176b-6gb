def parse_trade_log(lines: list[str]) -> dict[str, float]:
    """
    Parse lines like 'AAPL,BUY,10,150.5' or 'AAPL,SELL,5,155.0'
    and return net cash flow per ticker (SELL is positive cash flow, BUY is negative).
    Ignore empty lines or comment lines starting with '#'.
    """
    totals = {}
    for line in lines:
        # FIX BUG 1: strip whitespace so whitespace-only lines are treated as empty
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        ticker, side, qty, price = line.split(",")
        amount = int(qty) * float(price)
        # FIX BUG 2: BUY is negative cash flow, SELL is positive cash flow
        # FIX BUG 3: accumulate with += instead of overwriting
        if side == "BUY":
            totals[ticker] = totals.get(ticker, 0) - amount
        elif side == "SELL":
            totals[ticker] = totals.get(ticker, 0) + amount
    return totals
