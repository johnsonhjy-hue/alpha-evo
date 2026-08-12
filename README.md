# Alpha Evo

An extensible research framework for LLM-assisted, evolutionary alpha factor discovery on daily equity data.

Alpha Evo turns investment hypotheses into symbolic factor expressions, validates and executes them with a deterministic expression engine, evaluates them on a protected validation split, and evolves a low-correlation factor pool through reflection, mutation, and crossover. A mock LLM backend is included, so the complete research pipeline can run locally without an API key.

> **Research software only.** Alpha Evo does not provide investment advice. Backtest results are sensitive to data quality, universe construction, corporate actions, trading constraints, and transaction-cost assumptions.

## Highlights

- Pluggable market, fundamental, and derived-feature data sources
- Point-in-time joins for sparse fundamentals and other release-dated features
- Recursive-descent parser, typed AST, deterministic compiler, and structured errors
- Closed operator registry covering time-series, cross-sectional, mathematical, technical, logical, and conditional operators
- JSON-based hypothesis, factor, verification, and reflection agents
- Deterministic mock LLM backend and optional OpenAI Responses API backend
- Validation-only evolution with an explicit test-set access guard
- IC, RankIC, ICIR, RankICIR, complexity-adjusted reward, and functional redundancy filtering
- Reflection-driven mutation, mechanism-level crossover, and persisted trajectory archives
- LightGBM factor synthesis with a scikit-learn fallback
- Top-K dropout strategy backtest with configurable trading costs and tradability hooks

## Architecture

```mermaid
flowchart LR
    A["Market and point-in-time data"] --> B["Standard panel"]
    B --> C["Seed factors"]
    B --> D["Hypothesis agent"]
    D --> E["Factor agent"]
    C --> F["Parser, AST, and compiler"]
    E --> F
    F --> G["Constraints and verifier"]
    G --> H["Validation metrics"]
    H --> I["Trajectory archive"]
    I --> J["Reflection, mutation, crossover"]
    J --> F
    H --> K["Low-correlation factor pool"]
    K --> L["Model synthesis"]
    L --> M["Held-out strategy report"]
```

The implementation is organized into ten modules: data, operators, expression parsing and execution, LLM agents, constraints, evaluation and backtesting, trajectory persistence, evolutionary operators, factor-pool management, and end-to-end orchestration.

## Installation

Alpha Evo requires Python 3.10 or newer.

```bash
git clone https://github.com/johnsonhjy-hue/alpha-evo.git
cd alpha-evo
python -m pip install -e ".[dev]"
```

Optional dependencies:

```bash
# OpenAI backend
python -m pip install -e ".[llm,dev]"

# LightGBM synthesis
python -m pip install -e ".[model,dev]"

# Everything
python -m pip install -e ".[llm,model,dev]"
```

## Data Contract

Every provider returns a `pandas.DataFrame` indexed by:

```text
(datetime, instrument)
```

The default market-data adapter expects one CSV file per instrument and normalizes source columns to fields such as:

```text
open, high, low, close, volume, amount, vwap, market_cap
```

The included example mapping targets Chinese daily-equity CSV files encoded as GB18030 with a one-line preamble. Replace the mapping in `config.yaml` for other datasets. Raw market data is not included in this repository.

Set the data directory before running the example configuration:

```bash
# macOS / Linux
export ALPHA_EVO_DATA_PATH=/absolute/path/to/daily-csv-files
```

```powershell
# Windows PowerShell
$env:ALPHA_EVO_DATA_PATH = "D:\data\daily-csv-files"
```

The default forward label is:

```text
close[t + 2] / close[t + 1] - 1
```

Labels are normalized cross-sectionally by date. Review this convention against your market, execution timing, and adjusted-price policy before using the framework for research.

## Quick Start

The default configuration uses the deterministic mock backend:

```bash
alpha-evo --config config.yaml --rounds 1
```

Run directly from a source checkout without installing the package:

```bash
PYTHONPATH=src python -m alpha_evo.pipeline.run --config config.yaml --rounds 1
```

PowerShell equivalent:

```powershell
$env:PYTHONPATH = (Resolve-Path "src")
python -m alpha_evo.pipeline.run --config config.yaml --rounds 1
```

Create the final held-out model and strategy report:

```bash
alpha-evo --config config.yaml --final-report
```

Artifacts are written to `artifacts/` by default:

- `trajectories/*.json`: full factor lineage and repair history
- `mining_summary.json`: validation-stage factor-pool summary
- `final_report.json`: held-out model and strategy metrics
- `test_daily_returns.csv`: held-out daily strategy returns

The default configuration limits the first run to 200 instruments. Increase `data.max_instruments` only after checking runtime, memory use, and data conventions on a smaller universe.

## OpenAI Backend

Install the `llm` optional dependency, set an API key, and update `config.yaml`:

```bash
export OPENAI_API_KEY=your_api_key
```

```yaml
llm:
  backend: openai
  model: your-supported-model
  temperature: 0.2
  max_retries: 3
  api_key_env: OPENAI_API_KEY
```

Agent prompts are stored as package resources under `src/alpha_evo/prompts/`. LLM responses are parsed as JSON and then validated locally by the expression engine. Model availability and structured-output behavior can change, so select a model supported by your OpenAI project.

## Expression Language

Fields use a `$` prefix, operators are case-insensitive, and standard arithmetic is supported:

```text
RANK(
  TS_CORR(
    DELTA($close, 1) / $close,
    DELTA($volume, 1) / $volume,
    20
  ) * TS_MEAN(($close - $open) / $close, 5)
)
```

Expressions are parsed into an AST before execution. Unknown fields, unsupported operators, invalid tokens, and arity mismatches produce structured errors that can be passed to the repair agent.

The operator registry includes:

- Time series: `DELTA`, `DELAY`, `TS_MEAN`, `TS_STD`, `TS_RANK`, `TS_CORR`, `TS_ZSCORE`, and others
- Cross section: `RANK`, `ZSCORE`, `SCALE`, `MEAN`, `STD`, `MEDIAN`, and others
- Mathematics: `ABS`, `SIGN`, `LOG`, `EXP`, `SQRT`, `POW`, `INV`
- Technical analysis: `SMA`, `EMA`, `WMA`, `MACD`, `RSI`, Bollinger bands, regression operators, and others
- Logic and filtering: `GT`, `LT`, `AND`, `OR`, `WHERE`, `COUNT`, `SUMIF`, `FILTER`

Numerically unsafe operations return missing values instead of raising during factor execution.

## Extending Data Sources

Register additional sources through `DataManager`:

```python
from alpha_evo.data import DataManager, DataRequest, PointInTimeDataSource


class FundamentalSource(PointInTimeDataSource):
    namespace = "fundamental"

    def load(self, request: DataRequest):
        # Return a DataFrame indexed by (datetime, instrument).
        # datetime or effective_datetime must represent the date on which
        # the information became available to market participants.
        return fundamental_panel


manager = DataManager()
manager.register("fundamentals", FundamentalSource())
```

`PointInTimeDataSource` uses a backward as-of join for each instrument, preventing release-dated observations from appearing before their effective date. The same interface can support databases, Parquet datasets, APIs, alternative data, or precomputed features.

## Leakage Controls

`DataGuard` separates research access into explicit phases:

| Phase | Allowed splits |
| --- | --- |
| `development` | train, validation |
| `evolution` | validation only |
| `training` | train, validation |
| `final_report` | train, validation, test |

Evolution, reflection, and factor-pool admission operate on validation data only. Accessing the test split before the final reporting phase raises `DataLeakageError`.

This guard cannot compensate for upstream data leakage. Fundamental dates must be point-in-time correct, prices must use a deliberate corporate-action convention, and universe membership must avoid survivorship bias.

## Testing

```bash
python -m pytest -q
```

The test suite covers data-source extensibility, point-in-time joins, split protection, exchange-balanced file sampling, expression parsing and execution, numerical safety, evaluation metrics, and factor-pool redundancy filtering.

For a local real-data smoke test:

```bash
alpha-evo --config tests/smoke_config.yaml --rounds 0
```

The smoke configuration reads ten named instruments and exists only to verify data compatibility. It is not a performance benchmark or research result.

## Current Limitations

- The bundled strategy has hooks for tradability rules, but the example configuration does not provide suspension or limit-up/limit-down data.
- Corporate-action adjustment and benchmark construction are delegated to the data layer.
- The CSV adapter loads selected instrument files into memory; large universes may benefit from a Parquet or database provider.
- Hyperparameter tuning is intentionally minimal in the current model-synthesis stage.
- Real LLM behavior, cost, latency, and model support depend on the configured provider and account.

## Contributing

Issues and focused pull requests are welcome. Please include tests for changes to data timing, expression semantics, backtest accounting, or split isolation. Run `python -m pytest -q` before opening a pull request.
