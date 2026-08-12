import numpy as np
import pandas as pd
import pytest

from alpha_evo.data import DataGuard, DataLeakageError, DataManager, DataRequest, FeatureDataSource, PointInTimeDataSource, point_in_time_join
from alpha_evo.data.loader import CsvDirectorySource
from alpha_evo.config import ConfigError, load_config


class FundamentalSource(FeatureDataSource):
    namespace = "fundamental"

    def load(self, request):
        index = pd.MultiIndex.from_tuples([(pd.Timestamp("2024-01-02"), "a")], names=["datetime", "instrument"])
        return pd.DataFrame({"pe": [10.0]}, index=index)


class EffectiveDateFundamentalSource(PointInTimeDataSource):
    namespace = "fundamental"
    effective_date_field = "effective_datetime"

    def load(self, request):
        index = pd.MultiIndex.from_tuples([(pd.Timestamp("2023-12-31"), "a")], names=["datetime", "instrument"])
        return pd.DataFrame({"effective_datetime": [pd.Timestamp("2024-01-03")], "book_value": [10.0]}, index=index)


def test_extensible_source_registry():
    manager = DataManager()
    manager.register("fundamentals", FundamentalSource())
    result = manager.merge(["fundamentals"], DataRequest())
    assert result.columns.tolist() == ["fundamental.pe"]


def test_manager_uses_effective_date_for_fundamentals():
    index = pd.MultiIndex.from_product([pd.date_range("2024-01-01", periods=4), ["a"]], names=["datetime", "instrument"])

    class MarketSource(FeatureDataSource):
        namespace = "market"

        def load(self, request):
            return pd.DataFrame({"close": [1.0, 2.0, 3.0, 4.0]}, index=index)

    manager = DataManager()
    manager.register("market", MarketSource())
    manager.register("fundamentals", EffectiveDateFundamentalSource())
    result = manager.merge(["market", "fundamentals"], DataRequest())
    assert pd.isna(result.loc[(pd.Timestamp("2024-01-02"), "a"), "fundamental.book_value"])
    assert result.loc[(pd.Timestamp("2024-01-03"), "a"), "fundamental.book_value"] == 10.0


def test_data_guard_blocks_test_until_final():
    guard = DataGuard({"train": ["2020-01-01", "2020-12-31"], "valid": ["2021-01-01", "2021-12-31"], "test": ["2022-01-01", "2022-12-31"]})
    index = pd.MultiIndex.from_tuples([(pd.Timestamp("2022-01-02"), "a")], names=["datetime", "instrument"])
    series = pd.Series([1.0], index=index)
    with pytest.raises(DataLeakageError):
        guard.select(series, "test")
    with guard.phase("final_report"):
        assert len(guard.select(series, "test")) == 1


def test_point_in_time_join_never_uses_future_release():
    market_index = pd.MultiIndex.from_product([pd.date_range("2024-01-01", periods=4), ["a"]], names=["datetime", "instrument"])
    market = pd.DataFrame({"close": [1.0, 2.0, 3.0, 4.0]}, index=market_index)
    feature_index = pd.MultiIndex.from_tuples([(pd.Timestamp("2024-01-03"), "a")], names=["datetime", "instrument"])
    features = pd.DataFrame({"book_value": [10.0]}, index=feature_index)
    result = point_in_time_join(market, features)
    assert result.loc[(pd.Timestamp("2024-01-02"), "a"), "book_value"] != 10.0
    assert result.loc[(pd.Timestamp("2024-01-03"), "a"), "book_value"] == 10.0


def test_directory_sampling_balances_exchange_prefixes(tmp_path):
    for name in ("bj1.csv", "bj2.csv", "sh1.csv", "sh2.csv", "sz1.csv", "sz2.csv"):
        (tmp_path / name).touch()
    source = CsvDirectorySource(tmp_path, {}, default_max_instruments=3)
    paths = source._paths(DataRequest())
    assert {path.stem[:2] for path in paths} == {"sh", "sz", "bj"}


def test_config_expands_required_environment_variables(tmp_path, monkeypatch):
    config = tmp_path / "config.yaml"
    config.write_text(
        "data: {path: '${ALPHA_EVO_TEST_DATA}'}\n"
        "expression: {}\nevaluation: {}\nevolution: {}\nllm: {}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("ALPHA_EVO_TEST_DATA", str(tmp_path))
    assert load_config(config).get("data.path") == str(tmp_path)


def test_config_reports_missing_environment_variable(tmp_path, monkeypatch):
    config = tmp_path / "config.yaml"
    config.write_text(
        "data: {path: '${ALPHA_EVO_MISSING_DATA}'}\n"
        "expression: {}\nevaluation: {}\nevolution: {}\nllm: {}\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("ALPHA_EVO_MISSING_DATA", raising=False)
    with pytest.raises(ConfigError, match="ALPHA_EVO_MISSING_DATA"):
        load_config(config)
