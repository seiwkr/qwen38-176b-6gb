from trade_parser import parse_trade_log


def test_multiple_trades_accumulate():
    lines = [
        "AAPL,BUY,10,150.5",   # -1505.0
        "AAPL,SELL,5,155.0",   # +775.0
    ]
    result = parse_trade_log(lines)
    # Net for AAPL: -1505.0 + 775.0 = -730.0
    assert result["AAPL"] == -730.0, result


def test_whitespace_and_comment_lines_ignored():
    lines = [
        "",
        "   ",          # whitespace-only line (BUG 1 regression)
        "\t\t",
        "# a comment",
        "GOOG,BUY,2,100.0",  # -200.0
    ]
    result = parse_trade_log(lines)
    assert result == {"GOOG": -200.0}, result


def test_buy_sell_net_cash_flow_signs():
    lines = [
        "MSFT,BUY,1,50.0",   # BUY -> negative cash flow
        "MSFT,SELL,3,50.0",  # SELL -> positive cash flow
    ]
    result = parse_trade_log(lines)
    # Net: -50.0 + 150.0 = +100.0
    assert result["MSFT"] == 100.0, result


def test_multiple_tickers_independent():
    lines = [
        "AAPL,BUY,1,10.0",
        "IBM,SELL,2,5.0",
        "AAPL,SELL,1,10.0",
    ]
    result = parse_trade_log(lines)
    assert result["AAPL"] == 0.0, result   # -10 + 10
    assert result["IBM"] == 10.0, result   # +10


if __name__ == "__main__":
    test_multiple_trades_accumulate()
    test_whitespace_and_comment_lines_ignored()
    test_buy_sell_net_cash_flow_signs()
    test_multiple_tickers_independent()
    print("All tests passed")
