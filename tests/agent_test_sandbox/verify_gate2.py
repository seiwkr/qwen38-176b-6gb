def parse_trade_log(lines: list[str]) -> dict[str, float]:
    totals = {}
    for line in lines:
        if not line.strip() or line.strip().startswith('#'):
            continue
        parts = line.split(',')
        if len(parts) != 4:
            continue
        ticker, side, qty, price = [p.strip() for p in parts]
        amount = int(qty) * float(price)
        if side == 'BUY':
            amount = -amount
        elif side == 'SELL':
            pass
        totals[ticker] = totals.get(ticker, 0.0) + amount
    return totals



import unittest

class TestTradeParser(unittest.TestCase):
    def test_buy_and_sell_accumulation(self):
        lines = [
            "# trade log",
            "",
            "   ",
            "AAPL,BUY,10,100.0",
            "AAPL,SELL,5,120.0",
            "MSFT,SELL,2,250.0",
        ]
        res = parse_trade_log(lines)
        self.assertAlmostEqual(res["AAPL"], -1000.0 + 600.0)
        self.assertAlmostEqual(res["MSFT"], 500.0)

if __name__ == "__main__":
    unittest.main()
