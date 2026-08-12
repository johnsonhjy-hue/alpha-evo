from __future__ import annotations


SEED_FACTORS: dict[str, str] = {
    "momentum_5": "RANK(TS_PCTCHANGE($close,5))",
    "momentum_20": "RANK(TS_PCTCHANGE($close,20))",
    "reversal_1": "RANK(-TS_PCTCHANGE($close,1))",
    "volume_change": "RANK(TS_PCTCHANGE($volume,5))",
    "price_volume_corr": "RANK(-TS_CORR($close,$volume,20))",
    "intraday_return": "RANK(($close-$open)/$open)",
    "overnight_gap": "RANK(($open-DELAY($close,1))/DELAY($close,1))",
    "range_position": "RANK(($close-$low)/($high-$low))",
    "range_volatility": "RANK(TS_MEAN(($high-$low)/$close,10))",
    "close_volatility": "RANK(TS_STD(TS_PCTCHANGE($close,1),20))",
    "volume_zscore": "RANK(TS_ZSCORE($volume,20))",
    "turnover_proxy": "RANK($amount/$market_cap)",
    "vwap_deviation": "RANK(($close-$vwap)/$vwap)",
    "moving_average_gap": "RANK(($close-SMA($close,20))/SMA($close,20))",
    "ema_gap": "RANK((EMA($close,5)-EMA($close,20))/EMA($close,20))",
    "rsi_14": "RANK(RSI($close,14))",
    "bollinger_position": "RANK(($close-SMA($close,20))/TS_STD($close,20))",
    "liquidity": "RANK(LOG($amount))",
    "market_cap": "RANK(-LOG($market_cap))",
    "cash_flow_yield": "RANK($cash_flow_ttm/$market_cap)",
}


def compatible_seed_factors(fields: set[str]) -> dict[str, str]:
    from alpha_evo.factor import parse_expression

    result: dict[str, str] = {}
    for name, expression in SEED_FACTORS.items():
        required = {str(node.value) for node in parse_expression(expression).walk() if node.kind == "field"}
        if required <= fields:
            result[name] = expression
    return result

