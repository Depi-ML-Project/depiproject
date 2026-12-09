# EDA findings — features.csv

- Input: 289,548 observations and 100 symbols, including any benchmark.
- Ranking sample: 99 stocks, 2021-06-24 to 2026-11-24.
- Highest historical period return: DELL, 548.18%.
- Highest daily volatility: APP, 4.93%.
- Deepest maximum drawdown: APP, -91.90%.
- Median stock daily volatility: 1.81%.
- Supplied-return disagreements with retained consecutive closes: 5.
- Final labels not verifiable inside the file: 100.

## Business interpretation
Compare historical return with volatility and drawdown together. Review unusually large daily moves and active sessions before deciding whether they reflect source problems or real events. Sector and return correlations help describe shared behavior. None of these measurements guarantees a future return.

## Limitations
The data is a selected sample, not the full market. Selection from current constituents can introduce survivorship bias. The supplied cleaning code was not provided, so deleted records and indicator definitions cannot be fully audited. Consecutive retained observations can span missing trading sessions. Price adjustment settings and exceptional events need source confirmation. Common-period choices affect rankings. Volume measures count shares rather than cash value. The final available session may be stale or incomplete. Static EDA is not the interactive dashboard, and this EDA notebook does not train a predictive model.

## Dashboard handoff
Use a symbol/date filter, rebased-price chart, period return, volatility, drawdown, return histogram and volume chart. Recompute metrics for the selected period. Display the last available data date and source. The saved tables are a snapshot, not an automatically refreshing service. A scheduled collection/cleaning job must write updated input files; rerunning this notebook refreshes EDA exports. Live dashboard code should reuse calculations rather than execute notebook cells.
