import numpy as np
import pandas as pd
import pytest

from alpha_evo.factor import ExpressionCompiler, ExpressionConstraints, ExpressionError, parse_expression


def panel():
    dates = pd.date_range("2024-01-01", periods=30)
    index = pd.MultiIndex.from_product([dates, ["a", "b", "c"]], names=["datetime", "instrument"])
    sequence = np.arange(len(index), dtype=float) + 1
    return pd.DataFrame({"open": sequence, "high": sequence + 2, "low": sequence - 1, "close": sequence + 1, "volume": sequence + 100}, index=index)


def test_nested_expression_parses_and_executes():
    expression = "RANK(TS_CORR(DELTA($close,1)/$close,DELTA($volume,1)/$volume,20)*TS_MEAN(($close-$open)/$close,5))"
    node = parse_expression(expression)
    result = ExpressionCompiler().compile(node, panel())
    assert node.value == "RANK"
    assert result.notna().sum() > 0


def test_structured_unknown_operator_error():
    compiler = ExpressionCompiler()
    with pytest.raises(ExpressionError) as error:
        compiler.compile("MAGIC($close)", panel())
    assert error.value.error_type == "unknown_operator"
    assert error.value.position == 0


def test_numeric_safety_and_constraints():
    data = panel()
    data["close"] = 0.0
    result = ExpressionCompiler().compile("LOG($close)+INV($close)", data)
    assert result.isna().all()
    report = ExpressionConstraints(max_base_features=1).inspect("$open+$close")
    assert not report.passed

